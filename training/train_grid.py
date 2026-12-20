"""Train the grid-to-segment adapter with run_sft.py --stage grid.

The FocusOmni recipe uses --new_adapter --grid_only, training a fresh adapter
on labeled grids and reference time intervals. Mixed training is also supported
for earlier ablations.
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (Qwen2_5OmniProcessor,
                          Qwen2_5OmniThinkerForConditionalGeneration)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from grid_generator import generate_grid, build_time_mapping  # noqa: E402
from eval_core import SYSTEM_PROMPT_S1  # noqa: E402
from config import SYSTEM_PROMPT_SEGMENT, SYSTEM_PROMPT_REPLAY  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# Must match the hints used by phase-1 / eval (fixed protocol: options are
# shown for every option-bearing type, not only MC/emer).
TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
    "judge": " Please answer Yes or No within the <answer> </answer> tags.",
}


def build_question(s):
    problem = s.get('problem', '')
    pt = s.get('problem_type', 'free-form')
    opts = s.get('options') or []
    if opts:
        q = problem + ' Options:\n' + '\n'.join(opts) + '\n'
        hint_key = 'emer_ov_mc' if pt == 'emer_ov_mc' else 'multiple choice'
    elif pt == 'judge':
        q = problem
        hint_key = 'judge'
    else:
        q = problem
        hint_key = pt
    return q + TYPE_TEMPLATE.get(
        hint_key,
        ' Please provide your text answer within the <answer> </answer> tags.')


def check_video_has_audio(video_path):
    try:
        import av
        c = av.open(video_path)
        ok = any(s.type == 'audio' for s in c.streams)
        c.close()
        return ok
    except Exception:
        return False


class GridSampleDataset(Dataset):
    """Grid -> segment samples, built from phase-1 segment entries."""

    def __init__(self, segment_data, video_root, grid_cache, K, cell_size):
        self.data = segment_data
        self.video_root = video_root
        self.grid_cache = grid_cache
        self.K = K
        self.cell_size = cell_size
        os.makedirs(grid_cache, exist_ok=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        s = self.data[index]
        video_path = os.path.join(self.video_root, s['video'])
        stem = os.path.splitext(os.path.basename(video_path))[0]
        grid_path = os.path.join(self.grid_cache, f'{stem}_grid{self.K}x{self.K}.jpg')
        cells = None
        if not os.path.exists(grid_path):
            grid_path, cells, _ = generate_grid(
                video_path, K=self.K, cell_size=self.cell_size,
                output_dir=self.grid_cache)
        if cells is None:
            # Rebuild cell metadata if the grid was cached.
            dur = s.get('total_duration') or 60.0
            n = self.K * self.K
            seg = dur / n
            cells = [{'index': i, 'row': i // self.K, 'col': i % self.K,
                      'start': round(i * seg, 1), 'end': round((i + 1) * seg, 1)}
                     for i in range(n)]
        time_map = build_time_mapping(cells)

        problem = s.get('problem', '')
        options = s.get('options', [])
        question = build_question(s)
        user_text = (
            "Here is a grid overview showing the entire video timeline.\n"
            "Each cell contains one representative frame from its time interval.\n"
            "The time range is labeled above each cell.\n\n"
            f"{time_map}\n\n{question}"
        )
        seg = s['segment']
        target = f"<segment>{seg['start']:.1f}-{seg['end']:.1f}</segment>"

        message = [
            {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT_S1}]},
            {'role': 'user', 'content': [
                {'type': 'image', 'image': grid_path},
                {'type': 'text', 'text': user_text},
            ]},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': target}]},
        ]
        from qwen_omni_utils import process_mm_info
        audios, images, videos = process_mm_info(message, use_audio_in_video=False)
        return {'messages': message, 'images': images, 'audios': audios,
                'videos': videos}


class MixedVideoDataset(Dataset):
    """Video 4-tag samples + replay samples (phase-1 format)."""

    def __init__(self, segment_data, replay_data, video_root, processor,
                 max_video_frames, video_resolution, replay_ratio):
        self.segment = segment_data
        self.replay = replay_data
        self.video_root = video_root
        self.processor = processor
        self.max_video_frames = max_video_frames
        self.video_resolution = video_resolution
        self.replay_ratio = replay_ratio
        self.n = len(segment_data) + len(replay_data)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        use_replay = (self.replay and
                      index % 10 < int(round(self.replay_ratio * 10)))
        s = random.choice(self.replay) if use_replay else \
            self.segment[index % len(self.segment)]

        video_path = os.path.join(self.video_root, s['video'])
        data_type = s.get('data_type', 'video')
        has_seg = 'segment' in s
        if has_seg:
            seg = s['segment']
            assistant = (f"<segment>{seg['start']:.1f}-{seg['end']:.1f}</segment>"
                         f"<context>{s['context']}</context>"
                         f"<think>{s['think']}</think>"
                         f"<answer>{s['answer']}</answer>")
        else:
            assistant = (f"<context>{s['context']}</context>"
                         f"<think>{s['think']}</think>"
                         f"<answer>{s['answer']}</answer>")

        question = build_question(s)
        dur = s.get('total_duration') or 60.0
        n_frames = self.max_video_frames
        fps = n_frames / dur
        audio_present = check_video_has_audio(video_path)
        audio_clause = ', with the audio from the video' if audio_present else ''
        timing = (f"Here is a {data_type}{audio_clause} ({dur:.1f}s total). "
                  f"{n_frames} frames are uniformly sampled across the full "
                  f"duration (roughly one frame every {dur / n_frames:.1f}s).\n")
        user_content = [
            {'type': data_type, data_type: video_path,
             'max_frames': n_frames, 'fps': fps},
        ]
        if audio_present:
            user_content.append({'type': 'audio', 'audio': video_path})
        user_content.append({'type': 'text', 'text': timing + question})

        system_prompt = SYSTEM_PROMPT_SEGMENT if has_seg else SYSTEM_PROMPT_REPLAY
        message = [
            {'role': 'system', 'content': [{'type': 'text', 'text': system_prompt}]},
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': assistant}]},
        ]
        from qwen_omni_utils import process_mm_info
        audios, images, videos = process_mm_info(message, use_audio_in_video=False)
        return {'messages': message, 'images': images, 'audios': audios,
                'videos': videos}


class MixedDataset(Dataset):
    """Interleave grid samples with video samples at `grid_ratio`."""

    def __init__(self, grid_ds, video_ds, grid_ratio):
        self.grid_ds = grid_ds
        self.video_ds = video_ds
        self.grid_ratio = grid_ratio
        self.n = max(len(grid_ds), len(video_ds)) * 2

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if index % 100 < int(round(self.grid_ratio * 100)):
            return self.grid_ds[index % len(self.grid_ds)]
        return self.video_ds[index % len(self.video_ds)]


def collate_fn(batch, processor, use_audio_in_video=False):
    """Collate one sample (batch_size must be 1) with prompt-token masking.

    The prompt part (system + user, including the image/audio tokens) is
    computed separately and masked to -100, so the loss covers only the
    assistant target (matching the phase-1 recipe).
    """
    if len(batch) != 1:
        raise ValueError('train_mixed.py expects batch_size=1; use gradient accumulation')
    item = batch[0]

    # apply_chat_template returns a list when given a list of conversations;
    # always pass a one-element list and take element 0 so we get a plain str.
    full = processor.apply_chat_template(
        [item['messages']], tokenize=False, add_generation_prompt=False)
    full_text = full[0] if isinstance(full, (list, tuple)) else full
    prompt = processor.apply_chat_template(
        [item['messages'][:-1]], tokenize=False, add_generation_prompt=True)
    prompt_text = prompt[0] if isinstance(prompt, (list, tuple)) else prompt

    kwargs = dict(images=item['images'] or None,
                  videos=item['videos'] or None,
                  use_audio_in_video=use_audio_in_video)
    if item['audios']:
        kwargs['audio'] = item['audios']

    inputs = processor(text=[full_text], padding=True, return_tensors='pt', **kwargs)
    prompt_in = processor(text=[prompt_text], padding=True, return_tensors='pt', **kwargs)

    labels = inputs['input_ids'].clone()
    plen = prompt_in['input_ids'].shape[1]
    labels[:, :plen] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs['labels'] = labels
    return inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--processor_path', default=None)
    p.add_argument('--lora_path', default=None,
                   help='phase-1 adapter to continue from (omit with --new_adapter)')
    p.add_argument('--segment_data_path', required=True)
    p.add_argument('--replay_data_path', required=True)
    p.add_argument('--video_root', required=True)
    p.add_argument('--grid_cache', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--cell_size', type=int, default=340)
    p.add_argument('--video_resolution', type=int, default=448)
    p.add_argument('--max_video_frames', type=int, default=8)
    p.add_argument('--grid_ratio', type=float, default=0.5)
    p.add_argument('--replay_ratio', type=float, default=0.4)
    p.add_argument('--grid_only', action='store_true',
                   help='train only on grid->segment samples (dedicated grid adapter)')
    p.add_argument('--new_adapter', action='store_true',
                   help='start a fresh LoRA from the base model instead of continuing --lora_path')
    p.add_argument('--lora_rank', type=int, default=16)
    p.add_argument('--lora_alpha', type=int, default=32)
    p.add_argument('--lora_dropout', type=float, default=0.05)
    p.add_argument('--max_steps', type=int, default=1200)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--gradient_accumulation_steps', type=int, default=8)
    p.add_argument('--learning_rate', type=float, default=5e-6)
    p.add_argument('--checkpoint_every', type=int, default=200)
    p.add_argument('--log_every', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=1)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda:0')

    logger.info('Loading processor / base model')
    processor = Qwen2_5OmniProcessor.from_pretrained(
        args.processor_path or args.model_path, use_fast=False,
        local_files_only=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    res = args.video_resolution
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = res * res
        processor.video_processor.size = {'shortest_edge': res}
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {'shortest_edge': 448}

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    if args.new_adapter:
        from peft import LoraConfig, TaskType, get_peft_model
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            bias='none')
        model = get_peft_model(model, lora_cfg)
        logger.info('Started a fresh LoRA adapter from the base model')
    else:
        if not args.lora_path:
            raise SystemExit('--lora_path is required unless --new_adapter is set')
        model = PeftModel.from_pretrained(model, args.lora_path, is_trainable=True)
        logger.info(f'Continuing adapter: {args.lora_path}')
    model = model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    logger.info(f'Trainable params: {sum(p.numel() for p in trainable):,}')
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_steps)

    seg = json.load(open(args.segment_data_path, encoding='utf-8'))
    rep = json.load(open(args.replay_data_path, encoding='utf-8'))
    grid_ds = GridSampleDataset(seg, args.video_root, args.grid_cache,
                                args.K, args.cell_size)
    if args.grid_only:
        ds = grid_ds
        logger.info(f'Grid-only training: {len(grid_ds)} samples')
    else:
        video_ds = MixedVideoDataset(seg, rep, args.video_root, processor,
                                     args.max_video_frames, res, args.replay_ratio)
        ds = MixedDataset(grid_ds, video_ds, args.grid_ratio)
        logger.info(f'Mixed training: grid_ratio={args.grid_ratio}, '
                    f'{len(grid_ds)} grid / {len(seg)} segment / {len(rep)} replay')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=lambda b: collate_fn(b, processor))

    it = iter(loader)
    running = 0.0
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        micro = 0.0
        for _ in range(args.gradient_accumulation_steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            loss = model(**batch).loss / args.gradient_accumulation_steps
            loss.backward()
            micro += loss.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        running += micro

        if step % args.log_every == 0:
            logger.info(f'[step {step}] loss={running / args.log_every:.4f} '
                        f'lr={scheduler.get_last_lr()[0]:.2e} '
                        f'({time.time() - t0:.0f}s)')
            running = 0.0

        if step % args.checkpoint_every == 0:
            ckpt = os.path.join(args.output_dir, f'checkpoint-{step}')
            os.makedirs(ckpt, exist_ok=True)
            model.save_pretrained(ckpt)
            processor.tokenizer.save_pretrained(ckpt)
            logger.info(f'Saved {ckpt}')

    final = os.path.join(args.output_dir, 'final')
    os.makedirs(final, exist_ok=True)
    model.save_pretrained(final)
    processor.tokenizer.save_pretrained(final)
    logger.info(f'Done: {final}')


if __name__ == '__main__':
    main()
