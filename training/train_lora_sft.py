"""
LoRA SFT training for HumanOmniV2: learning <segment> prefix while preserving
context/think/answer capabilities.

[v4] Same as retrain_v3 (train-split-only clean SFT of the original recipe)
EXCEPT the SFT is full-modality: every sample also carries the video's own
audio track ("Here is a video, with the audio from the video."). The eval is
identical (concat-style two-stage grid pipeline with segment-cropped audio).

Strategy (方案 A):
  - Freeze all base weights
  - Add LoRA adapters to attention layers (q/k/v/o proj)
  - Loss mask: for segment samples, only <segment>...</segment> tokens get loss
  - Data mixing: blend segment data with original QA data (replay) to prevent forgetting

Usage:
  torchrun --nproc_per_node=8 train_lora_sft.py \
      --model_path /path/to/HumanOmniV2 \
      --segment_data_path data/segment_train.jsonl \
      --replay_data_path data/replay_train.jsonl \
      --output_dir ./output/lora_segment \
      --batch_size 1 \
      --gradient_accumulation_steps 8 \
      --max_steps 2000
"""

import os
import sys
import gc
import json
import math
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.utils import clip_grad_norm_

import av
from tqdm import tqdm

from transformers import (
    Qwen2_5OmniThinkerForConditionalGeneration,
    Qwen2_5OmniProcessor,
    get_cosine_schedule_with_warmup,
)
from qwen_omni_utils import process_mm_info

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
)

# Add parent to path for config import if needed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    LoRAConfig,
    TrainingConfig,
    SegmentOutputFormat,
    SYSTEM_PROMPT_SEGMENT,
    SYSTEM_PROMPT_REPLAY,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [RANK %(rank)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Utility: check if video has audio
# ═══════════════════════════════════════════════════════════════════════

def check_video_has_audio(video_path: str) -> bool:
    try:
        container = av.open(video_path)
        for stream in container.streams:
            if stream.type == "audio":
                return True
        return False
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════
# Core: loss masking — find <segment>...</segment> token span
# ═══════════════════════════════════════════════════════════════════════

class SegmentLossMasker:
    """
    Simple full-loss label creation for the 4-tag format.

    All tokens in the target text get real token IDs.
    LoRA's tiny parameter footprint (0.1%) prevents catastrophic forgetting.
    """

    def __init__(self, tokenizer, seg_fmt: SegmentOutputFormat):
        self.tokenizer = tokenizer
        self.seg_fmt = seg_fmt

    def format_target_text(
        self,
        segment_start: Optional[float],
        segment_end: Optional[float],
        context: str,
        think: str,
        answer: str,
    ) -> str:
        """Build full target text."""
        parts = []
        if segment_start is not None and segment_end is not None:
            parts.append(self.seg_fmt.format_segment(segment_start, segment_end))
        parts.append(f"<context>{context}</context>")
        parts.append(f"<think>{think}</think>")
        parts.append(f"<answer>{answer}</answer>")
        return "".join(parts)

    def create_labels(self, target_text: str) -> torch.Tensor:
        """All tokens get real IDs — full loss on the entire 4-tag sequence."""
        full_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
        return torch.tensor(full_ids, dtype=torch.long)


# ═══════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════

class MixedSegmentDataset(Dataset):
    """
    Mixed dataset: segment-annotated samples + original QA replay samples.

    Expected JSONL format for segment data:
    {
        "video": "relative/path/to/video.mp4",
        "data_type": "video",
        "segment": {"start": 3.5, "end": 7.2},
        "context": "The video shows a person in a park...",
        "think": "From 3.5s to 7.2s, the person is jumping repeatedly...",
        "answer": "The person jumps."
    }

    Expected JSONL format for replay data:
    {
        "video": "relative/path/to/video.mp4",
        "data_type": "video",
        "context": "...",
        "think": "...",
        "answer": "..."
    }
    """

    def __init__(
        self,
        segment_data: List[dict],
        replay_data: List[dict],
        processor: Qwen2_5OmniProcessor,
        video_root: str,
        masker: SegmentLossMasker,
        replay_ratio: float = 0.4,
        max_video_frames: int = 8,
        video_fps: float = 1.0,
    ):
        self.processor = processor
        self.video_root = video_root
        self.masker = masker
        self.replay_ratio = replay_ratio
        self.max_video_frames = max_video_frames
        self.video_fps = video_fps

        self.segment_samples = segment_data
        self.replay_samples = replay_data

        # We'll interleave: each "virtual" index maps to either segment or replay
        # based on replay_ratio. This keeps the DataLoader simple.
        self.segment_len = len(self.segment_samples)
        self.replay_len = len(self.replay_samples)

        # Total virtual length: ensure replay_ratio of samples come from replay
        if self.replay_len > 0 and self.replay_ratio > 0:
            # virtual_len * replay_ratio ≈ replay_len (cycle through replay)
            # or just: for every segment sample, add replay_ratio/(1-replay_ratio) replay samples
            pass

        logger.info(f"Loaded {self.segment_len} segment samples, {self.replay_len} replay samples")

    def __len__(self):
        # Total: segment samples + enough replay to hit replay_ratio
        if self.replay_len == 0 or self.replay_ratio <= 0:
            return self.segment_len
        # For each batch, we want replay_ratio fraction from replay.
        # Return total such that replay_len gives desired ratio when cycled.
        total = max(self.segment_len, int(self.segment_len / max(1 - self.replay_ratio, 0.01)))
        return total

    def __getitem__(self, index: int):
        # Decide: segment or replay based on replay_ratio
        use_replay = (
            self.replay_len > 0
            and self.replay_ratio > 0
            and (index % int(1 / max(self.replay_ratio, 0.01))) < int(1 / max(self.replay_ratio, 0.01)) * self.replay_ratio
        )

        if use_replay:
            # Cycle through replay data
            replay_idx = (index // max(1, int(1 / self.replay_ratio))) % self.replay_len
            sample = self.replay_samples[replay_idx]
            has_segment = False
            system_prompt = SYSTEM_PROMPT_REPLAY
        else:
            seg_idx = index % self.segment_len
            sample = self.segment_samples[seg_idx]
            has_segment = True
            system_prompt = SYSTEM_PROMPT_SEGMENT

        return self._process_sample(sample, has_segment, system_prompt)

    def _process_sample(self, sample: dict, has_segment: bool, system_prompt: str) -> dict:
        """
        Build a full conversation (system + user + assistant) — matching the
        proven approach from sft_fixed_validation.py / sft_concat.py.

        The assistant turn contains the complete 4-tag solution. The collate
        function handles tokenization and label masking.
        """
        video_path = os.path.join(self.video_root, sample["video"])
        data_type = sample.get("data_type", "video")

        # ── Build target text (assistant response) ──
        if has_segment and "segment" in sample:
            seg = sample["segment"]
            seg_start, seg_end = seg["start"], seg["end"]
        else:
            seg_start, seg_end = None, None
        assistant_text = self.masker.format_target_text(
            segment_start=seg_start,
            segment_end=seg_end,
            context=sample["context"],
            think=sample["think"],
            answer=sample["answer"],
        )

        # ── Build user message (matching sft_concat.py / sft_fixed_validation.py) ──
        problem = sample.get("problem", "")
        problem_type = sample.get("problem_type", "free-form")
        options = sample.get("options", [])

        if problem_type in ('multiple choice', 'emer_ov_mc') and options:
            question = problem + " Options:\n"
            for op in options:
                question += op + "\n"
        else:
            question = problem

        TYPE_TEMPLATE = {
            "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
            "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
            "free-form": " Please provide your text answer within the <answer> </answer> tags.",
            "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
            "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
            "judge": " Please answer Yes or No within the <answer> </answer> tags.",
        }
        type_hint = TYPE_TEMPLATE.get(problem_type,
            " Please provide your text answer within the <answer> </answer> tags.")

        # Adaptive frame sampling
        total_duration = sample.get("total_duration", None)
        # ── [v4] full-modality SFT: every sample also carries the video's own
        #    audio track, matching the full-modality eval protocol. ──
        audio_present = data_type == 'video' and check_video_has_audio(video_path)
        audio_clause = ", with the audio from the video" if audio_present else ""
        if total_duration and total_duration > 0 and data_type == 'video':
            fps = self.max_video_frames / total_duration
            n_frames = self.max_video_frames
            interval = total_duration / self.max_video_frames
            timing_text = (
                f"Here is a {data_type}{audio_clause} ({total_duration:.1f}s total). "
                f"{n_frames} frames are uniformly sampled across the full duration "
                f"(roughly one frame every {interval:.1f}s).\n"
            )
            video_kwargs = {"max_frames": n_frames, "fps": fps}
        else:
            timing_text = f"Here is a {data_type}{audio_clause}.\n"
            video_kwargs = {"max_frames": self.max_video_frames, "fps": self.video_fps}

        user_text = timing_text + question + "\n" + type_hint

        # ── Build full conversation with assistant turn ──
        # This is the proven pattern: assistant content is part of the message,
        # chat template with add_generation_prompt=False wraps everything correctly.
        user_content = [
            {"type": data_type, data_type: video_path, **video_kwargs},
        ]
        if audio_present:
            user_content.append({"type": "audio", "audio": video_path})
        user_content.append({"type": "text", "text": user_text})

        message = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [
                {"type": "text", "text": assistant_text.rstrip()}
            ]},
        ]

        audios, images, videos = process_mm_info(message, use_audio_in_video=False)

        return {
            "messages": message,
            "images": images,
            "audios": audios,
            "videos": videos,
        }


# ═══════════════════════════════════════════════════════════════════════
# Collate function
# ═══════════════════════════════════════════════════════════════════════

def collate_fn(batch: List[dict], processor, use_audio_in_video: bool = False) -> dict:
    """
    Collate matching sft_fixed_validation.py / sft_concat.py.

    - Messages include system + user + assistant turns.
    - Labels are created by cloning input_ids and masking prompt + special tokens.
    - All chat template / tokenization goes through the processor consistently.
    """
    images, videos, audios, prompts = [], [], [], []
    prompt_len_map = []

    tokenizer = processor.tokenizer

    for each in batch:
        prompts.append(each["messages"])

        # Compute prompt length: system + user only, with generation prompt
        prompt_only = [m for m in each["messages"] if m["role"] != "assistant"]
        prompt_only_text = processor.apply_chat_template(
            [prompt_only], tokenize=False, add_generation_prompt=True
        )[0]
        # Compute prompt length: system + user only, with generation prompt.
        # [v4] audio MUST be passed here too: without it the <|AUDIO|> tokens
        # do not expand to the real audio token span and the prompt mask would
        # be misaligned (loss leaks into the prompt).
        prompt_only_inputs = processor(
            text=[prompt_only_text],
            images=each["images"] if each["images"] else None,
            videos=each["videos"] if each["videos"] else None,
            audio=each["audios"] if each["audios"] else None,
            return_tensors="pt",
            use_audio_in_video=use_audio_in_video,
        )
        prompt_len_map.append(prompt_only_inputs["input_ids"].shape[1])

        if each["images"] is not None:
            images.extend(each["images"])
        if each["audios"] is not None:
            audios.extend(each["audios"])
        if each["videos"] is not None:
            videos.extend(each["videos"])

    if len(images) == 0: images = None
    if len(audios) == 0: audios = None
    if len(videos) == 0: videos = None

    # Tokenize full messages (system + user + assistant)
    texts = processor.apply_chat_template(
        prompts, tokenize=False, add_generation_prompt=False,
    )

    batch_out = processor(
        text=texts,
        images=images,
        audio=audios,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )

    labels = batch_out["input_ids"].clone()

    # Mask prompt (system + user) — only assistant gets loss
    for i, prompt_len in enumerate(prompt_len_map):
        labels[i, :prompt_len] = -100

    # Mask special tokens (same as working scripts)
    labels[labels == tokenizer.pad_token_id] = -100
    for tok_name in ["image_token", "video_token", "audio_token"]:
        if hasattr(processor, tok_name):
            tok_id = tokenizer.convert_tokens_to_ids(getattr(processor, tok_name))
            if isinstance(tok_id, int) and tok_id != tokenizer.unk_token_id:
                labels[labels == tok_id] = -100

    batch_out["labels"] = labels
    return batch_out


# ═══════════════════════════════════════════════════════════════════════
# LoRA model builder
# ═══════════════════════════════════════════════════════════════════════

def build_lora_model(
    base_model_path: str,
    lora_cfg: LoRAConfig,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = True,
) -> PeftModel:
    """
    Load the base HumanOmniV2 model and wrap with LoRA adapters.
    All base weights are frozen; only LoRA weights are trainable.
    """
    logger.info(f"Loading base model from {base_model_path} ...")

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=dtype,
        local_files_only=True,
    )

    # Enable gradient checkpointing for memory efficiency
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        # Ensure inputs require grad for checkpointing to work
        model.enable_input_require_grads()

    # ── LoRA config ──
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.rank,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=lora_cfg.target_modules,
        bias="none",
        # modules_to_save=None,  # We don't save any full modules
    )

    model = get_peft_model(model, peft_config)

    # Log trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    logger.info(f"LoRA target modules: {lora_cfg.target_modules}")

    return model


# ═══════════════════════════════════════════════════════════════════════
# Data loading helpers
# ═══════════════════════════════════════════════════════════════════════

def load_jsonl(path: str) -> List[dict]:
    """Load a JSONL or JSON file."""
    data = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                data = loaded
            else:
                data = [loaded]
    else:
        raise ValueError(f"Unsupported file format: {path}")
    return data


# ═══════════════════════════════════════════════════════════════════════
# Main training function
# ═══════════════════════════════════════════════════════════════════════

def train():
    # ── Parse args ──
    parser = argparse.ArgumentParser(description="LoRA SFT: learn <segment> prefix for HumanOmniV2")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--segment_data_path", type=str, required=True)
    parser.add_argument("--replay_data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./output/lora_segment")
    parser.add_argument("--video_root", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--replay_ratio", type=float, default=0.4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_video_frames", type=int, default=8)
    parser.add_argument("--video_resolution", type=int, default=448,
                        help="shortest edge of training video frames")
    parser.add_argument("--video_fps", type=float, default=1.0)
    parser.add_argument("--checkpoint_every", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    # ── DataLoader robustness (video decoding accumulates worker memory) ──
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--worker_restart_every", type=int, default=0,
                        help="Recreate the train DataLoader every N steps (0 = off)")
    # ── Periodic test-split eval (concat-style two-stage, full modality) ──
    parser.add_argument("--test_eval_every", type=int, default=0,
                        help="Run the test-split eval every N steps (0 = off)")
    parser.add_argument("--test_eval_data_root", type=str, default="")
    parser.add_argument("--test_eval_split_file", type=str, default="")
    parser.add_argument("--test_eval_split_name", type=str, default="test")
    parser.add_argument("--test_eval_grid_size", type=int, default=3)
    parser.add_argument("--test_eval_frames", type=int, default=8)
    parser.add_argument("--test_eval_resolution", type=int, default=896)
    parser.add_argument("--test_eval_no_audio", action="store_true",
                        help="Disable the audio branch of the test eval")
    parser.add_argument("--test_eval_max_samples", type=int, default=0,
                        help="0 = full split (debugging knob)")
    parser.add_argument("--test_eval_best", type=int, default=1,
                        help="Also eval the val-loss 'best' adapter after training")
    args = parser.parse_args()

    if args.processor_path is None:
        args.processor_path = args.model_path

    if args.test_eval_every > 0:
        if not (args.test_eval_data_root and args.test_eval_split_file):
            raise SystemExit("--test_eval_every requires --test_eval_data_root "
                             "and --test_eval_split_file")
        # Fail fast if the eval module cannot even be imported.
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_eval import run_test_eval  # noqa: F401

    # ── Distributed init ──
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main = (rank == 0)
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True

    # Configure logger with rank
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO if is_main else logging.WARNING,
        format=f"[%(asctime)s] [RANK {rank}] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Reproducibility ──
    torch.manual_seed(args.seed + rank)

    # ── Load processor ──
    logger.info(f"Loading processor from {args.processor_path} ...")
    processor = Qwen2_5OmniProcessor.from_pretrained(
        args.processor_path, use_fast=False, local_files_only=True,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    pad_token_id = processor.tokenizer.pad_token_id
    logger.info(f"pad_token_id={pad_token_id}, eos_token_id={processor.tokenizer.eos_token_id}")

    # ── Constrain video frame resolution to avoid OOM ──
    res = args.video_resolution
    if hasattr(processor, 'video_processor'):
        processor.video_processor.fps = 1.0
        processor.video_processor.max_frames = args.max_video_frames
        processor.video_processor.size = {"shortest_edge": res}
        processor.video_processor.max_pixels = res * res
        logger.info(f"Video processor: max_frames={args.max_video_frames}, "
                    f"shortest_edge={res}, max_pixels={res * res}")
    if hasattr(processor, 'image_processor'):
        # grid images must match the eval-time image processor settings
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {"shortest_edge": 448}

    # ── Build LoRA model ──
    lora_cfg = LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha)
    dtype = torch.bfloat16 if args.model_path != "fp32" else torch.float32
    model = build_lora_model(args.model_path, lora_cfg, dtype=dtype)
    model = model.to(device)

    # ── Load data ──
    logger.info(f"Loading segment data from {args.segment_data_path} ...")
    segment_data = load_jsonl(args.segment_data_path)
    replay_data = []
    if args.replay_data_path and os.path.exists(args.replay_data_path):
        logger.info(f"Loading replay data from {args.replay_data_path} ...")
        replay_data = load_jsonl(args.replay_data_path)

    seg_fmt = SegmentOutputFormat()
    masker = SegmentLossMasker(processor.tokenizer, seg_fmt)

    dataset = MixedSegmentDataset(
        segment_data=segment_data,
        replay_data=replay_data,
        processor=processor,
        video_root=args.video_root,
        masker=masker,
        replay_ratio=args.replay_ratio,
        max_video_frames=args.max_video_frames,
        video_fps=args.video_fps,
    )

    # ── Train / eval split (85/15, same as sft_concat.py) ──
    n_total = len(dataset)
    n_eval = max(1, int(n_total * 0.15))
    n_train = n_total - n_eval
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_eval],
        generator=torch.Generator().manual_seed(args.seed),
    )
    logger.info(f"Split: train={n_train}, eval={n_eval}")

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) \
        if world_size > 1 else None
    eval_sampler = DistributedSampler(eval_dataset, num_replicas=world_size, rank=rank, shuffle=False) \
        if world_size > 1 else None

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=lambda b: collate_fn(b, processor, use_audio_in_video=False),
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        sampler=eval_sampler,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
        drop_last=False,
        collate_fn=lambda b: collate_fn(b, processor, use_audio_in_video=False),
    )

    # ── Optimizer & scheduler ──
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    total_steps = args.max_steps
    warmup_steps = int(total_steps * 0.05)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── WandB (main process only) ──
    if is_main and args.wandb_project:
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        except ImportError:
            logger.warning("wandb not installed; skipping logging.")

    # ── Training state ──
    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    accumulated_loss = 0.0
    best_loss = float("inf")

    model.train()
    logger.info(f"Starting training: {total_steps} steps, "
                f"batch_size={args.batch_size}, grad_accum={args.gradient_accumulation_steps}, "
                f"effective_batch={(args.batch_size * args.gradient_accumulation_steps * world_size)}")

    progress = tqdm(total=total_steps, desc="Training", disable=not is_main)

    # ── Eval helper ──
    @torch.no_grad()
    def run_eval() -> float:
        model.eval()
        total_eval_loss = 0.0
        n_batches = 0
        for eval_batch in eval_dataloader:
            eval_batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in eval_batch.items()
            }
            outputs = model(**eval_batch)
            total_eval_loss += outputs.loss.item()
            n_batches += 1
        model.train()
        return total_eval_loss / max(n_batches, 1)

    # ── Test-split eval helper (best-effort: never kills training) ──
    eval_out_dir = os.path.join(args.output_dir, "test_eval")
    if args.test_eval_every > 0:
        os.makedirs(eval_out_dir, exist_ok=True)

    def run_concat_test_eval(tag, adapter_path=None):
        out_path = os.path.join(eval_out_dir, f"step_{tag}.json")
        try:
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
            if adapter_path:
                model.load_adapter(adapter_path, adapter_name="eval_tmp",
                                   is_trainable=False)
                model.set_adapter("eval_tmp")
            try:
                summary = run_test_eval(
                    model, processor, device,
                    data_root=args.test_eval_data_root,
                    split_file=args.test_eval_split_file,
                    split_name=args.test_eval_split_name,
                    out_path=out_path,
                    grid_size=args.test_eval_grid_size,
                    max_frames=args.test_eval_frames,
                    resolution=args.test_eval_resolution,
                    use_audio=not args.test_eval_no_audio,
                    max_samples=(args.test_eval_max_samples or None),
                    grid_cache=os.path.join(eval_out_dir, "grid_cache"),
                    log=logger.info,
                )
            finally:
                if adapter_path:
                    model.set_adapter("default")
                    model.delete_adapter("eval_tmp")
            logger.info(f"[test-eval {tag}] acc={summary['mean_answer_accuracy']:.4f} "
                        f"iou={summary['mean_segment_iou']:.4f} (n={summary['total_samples']})")
            hist_path = os.path.join(eval_out_dir, "history.json")
            hist = []
            if os.path.exists(hist_path):
                with open(hist_path, 'r', encoding='utf-8') as f:
                    hist = json.load(f)
            hist.append({'tag': str(tag),
                         'acc': summary['mean_answer_accuracy'],
                         'iou': summary['mean_segment_iou'],
                         'n': summary['total_samples'],
                         'file': os.path.basename(out_path)})
            with open(hist_path, 'w', encoding='utf-8') as f:
                json.dump(hist, f, indent=1)
        except Exception:
            logger.exception(f"[test-eval {tag}] FAILED — training continues")
        finally:
            try:
                model.gradient_checkpointing_enable()
                model.enable_input_require_grads()
            except Exception:
                pass

    # ── Training loop ──
    data_iter = iter(train_dataloader)

    while global_step < total_steps:
        # Accumulate gradients
        micro_losses = []
        for micro_step in range(args.gradient_accumulation_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dataloader)
                batch = next(data_iter)
                if world_size > 1:
                    train_sampler.set_epoch(train_sampler.epoch + 1)  # type: ignore[union-attr]

            # Move batch to device
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Forward
            outputs = model(**batch)
            loss = outputs.loss

            # Scale loss for gradient accumulation
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            micro_losses.append(loss.item() * args.gradient_accumulation_steps)

        # ── Step ──
        clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        global_step += 1
        step_loss = sum(micro_losses) / len(micro_losses)
        accumulated_loss += step_loss

        # ── Eval ──
        if global_step % args.eval_steps == 0 and is_main:
            eval_loss = run_eval()
            logger.info(f"[Step {global_step}] eval_loss={eval_loss:.4f}, train_loss={step_loss:.4f}")
            if args.wandb_project:
                wandb.log({"eval/loss": eval_loss, "eval/step": global_step})
            if eval_loss < best_loss:
                best_loss = eval_loss
                best_dir = os.path.join(args.output_dir, "best")
                model.save_pretrained(best_dir)
                logger.info(f"Best model saved (eval_loss={eval_loss:.4f})")

        # ── Logging ──
        if global_step % args.log_every == 0 and is_main:
            avg_loss = accumulated_loss / args.log_every
            lr = scheduler.get_last_lr()[0]
            progress.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{lr:.2e}"})
            progress.update(args.log_every)

            if args.wandb_project:
                wandb.log({
                    "train/loss": step_loss,
                    "train/avg_loss": avg_loss,
                    "train/lr": lr,
                    "train/step": global_step,
                })

            accumulated_loss = 0.0

        # ── Checkpoint ──
        if global_step % args.checkpoint_every == 0 and is_main:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
            os.makedirs(ckpt_dir, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            processor.tokenizer.save_pretrained(ckpt_dir)
            logger.info(f"Checkpoint saved to {ckpt_dir}")
            if step_loss < best_loss:
                best_loss = step_loss
                best_dir = os.path.join(args.output_dir, "best")
                model.save_pretrained(best_dir)
                logger.info(f"Best model saved (loss={best_loss:.4f})")

        # ── Periodic test-split eval (concat-style, full modality) ──
        if (args.test_eval_every > 0 and is_main
                and global_step % args.test_eval_every == 0):
            # keep an adapter on disk for every evaluated step, even when
            # test_eval_every != checkpoint_every
            if global_step % args.checkpoint_every != 0:
                ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                os.makedirs(ckpt_dir, exist_ok=True)
                model.save_pretrained(ckpt_dir)
                processor.tokenizer.save_pretrained(ckpt_dir)
                logger.info(f"Checkpoint saved to {ckpt_dir} (test-eval step)")
            run_concat_test_eval(global_step)

        # ── DataLoader worker restart (releases memory accumulated by
        #    video decoding in the workers) ──
        if (args.worker_restart_every > 0
                and global_step % args.worker_restart_every == 0):
            del data_iter
            gc.collect()
            data_iter = iter(train_dataloader)
            if is_main:
                logger.info(f"DataLoader recreated at step {global_step}")

    # ── Final save ──
    if is_main:
        final_dir = os.path.join(args.output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        model.save_pretrained(final_dir)
        processor.tokenizer.save_pretrained(final_dir)

        # Save training config for reproducibility
        with open(os.path.join(args.output_dir, "training_config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

        logger.info(f"Training complete. Final model saved to {final_dir}")
        logger.info(f"To load: PeftModel.from_pretrained(base_model, '{final_dir}')")

        # ── Test evals for steps not covered by the periodic cadence + best ──
        if args.test_eval_every > 0:
            if global_step % args.test_eval_every != 0:
                run_concat_test_eval(global_step)
            best_dir = os.path.join(args.output_dir, "best")
            if args.test_eval_best and os.path.isdir(best_dir):
                run_concat_test_eval("best", adapter_path=best_dir)

    progress.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
