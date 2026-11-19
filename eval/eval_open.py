"""Local open-source model eval on ConcatBench (8-frame uniform protocol).

Supports:
  --model qwen3vl    Qwen3VLForConditionalGeneration (transformers >= 4.57)
  --model internvl3  InternVLChatModel + trust_remote_code (transformers ~4.52 OK)
  --model gemma3     Gemma3ForConditionalGeneration (27B-it, one 80 GB GPU)
  --model humanomniv2  HumanOmniV2 (Qwen2.5-Omni-7B thinker), 8-frame video-only

Same protocol as api_eval.py: N frames uniformly sampled over the full
duration, identical question construction (options for every option-bearing
type, multi-letter hint for emer_ov_mc), identical answer extraction/scoring.
Output JSON matches api_eval.py (summary + details), so make_table.py can
consume it.

Usage:
  python eval_open.py --model qwen3vl --model_path /path/Qwen3-VL-8B-Instruct \
      --data_root /path/ConcatBench --split_file .../split_v2_70_10_20.json \
      --split_name test --n_frames 8 --max_samples 0 \
      --output ../results/local_qwen3vl_8f_test.json
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict


# ── Data / frames ────────────────────────────────────────────────────

def extract_frames(video_path, n):
    """Uniform midpoint sampling, identical to api_eval.extract_frames."""
    import av
    container = av.open(video_path)
    stream = container.streams.video[0]
    duration = float(stream.duration * stream.time_base) if stream.duration else 60.0
    duration = max(duration, 0.1)
    frames = []
    for i in range(n):
        ts = duration * (i + 0.5) / n
        container.seek(int(ts * av.time_base), stream=stream)
        for frame in container.decode(stream):
            frames.append(frame.to_image().convert('RGB'))
            break
    container.close()
    if not frames:
        raise RuntimeError(f'no frames decoded from {video_path}')
    while len(frames) < n:
        frames.append(frames[-1])
    return frames, duration


def has_audio_stream(video_path):
    """True if the file carries at least one audio stream."""
    try:
        import av
        container = av.open(video_path)
        found = any(s.type == 'audio' for s in container.streams)
        container.close()
        return found
    except Exception:
        return False


def build_question(item):
    pt = item.get('problem_type', 'free-form')
    opts = item.get('options') or []
    if opts:
        q = item['problem'] + ' Options:\n' + '\n'.join(opts)
        if pt == 'emer_ov_mc':
            q += (' Please provide only the single or multiple option letters '
                  '(e.g., A for single option or A,E for multi option).')
        else:
            q += ' Please answer with the option letter only.'
    elif pt == 'judge':
        q = item['problem'] + ' Please answer Yes or No.'
    else:
        q = item['problem']
    return q


# ── Answer extraction / scoring (same as api_eval) ───────────────────

def extract_letter(text):
    text = text.strip()
    if len(text) == 1 and text.isalpha():
        return text.upper()
    m = re.search(r'FINAL_ANSWER\s*:\s*([A-Fa-f])', text)
    if m:
        return m.group(1).upper()
    m = re.search(r'(?:answer\s*(?:is|:)?|choose|select|option|pick)\s*\(?([A-Fa-f])\)?',
                  text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r'(?:^|\s)\(?([A-Fa-f])\)?\.\s*$', text)
    if m:
        return m.group(1).upper()
    letters = re.findall(r'\b([A-F])\b', text)
    if letters:
        return letters[-1]
    return text[:1].upper() if text else "?"


def extract_letter_set(text):
    text = text.strip()
    if not text:
        return "?"
    m = re.fullmatch(r'\s*([A-Fa-f](?:\s*[,;/&]\s*[A-Fa-f])*)\s*[.]?\s*', text)
    if m:
        return ','.join(sorted({x.upper() for x in re.findall(r'[A-Fa-f]', m.group(1))}))
    m = re.search(r'(?i)(?:answer[s]?\s*(?:is|are|:)?|final_answer\s*:)\s*'
                  r'\**\(?([A-F](?:\s*(?:[,;/&]|and)\s*[A-F])*)\)?\**', text)
    if m:
        return ','.join(sorted(set(re.findall(r'[A-F]', m.group(1).upper()))))
    m = re.search(r'([A-F](?:\s*,\s*[A-F])+)\s*\.?\s*$', text)
    if m:
        return ','.join(sorted(set(re.findall(r'[A-F]', m.group(1)))))
    return extract_letter(text)


def answer_acc_normalized(pred, gt, problem_type):
    pred, gt = str(pred).strip(), str(gt).strip()
    if problem_type == 'judge':
        p = re.sub(r'[^a-z]', '', pred.lower())
        g = re.sub(r'[^a-z]', '', gt.lower())
        if p.startswith('yes') and g.startswith('yes'):
            return 1.0
        if p.startswith('no') and g.startswith('no'):
            return 1.0
        return 1.0 if p == g else 0.0
    if problem_type == 'emer_ov_mc' and ',' in gt:
        def norm(s):
            return ','.join(sorted(x.strip().upper()
                                   for x in s.replace(' ', '').split(',') if x.strip()))
        return 1.0 if norm(pred) == norm(gt) else 0.0
    return 1.0 if pred.upper() == gt.upper() else 0.0


# ── Model backends ───────────────────────────────────────────────────

class Qwen3VLBackend:
    name = 'qwen3vl'

    def __init__(self, model_path, max_new_tokens):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        ver = tuple(int(x) for x in re.findall(r'\d+', transformers.__version__)[:2])
        if ver < (4, 57):
            raise RuntimeError(
                f'transformers {transformers.__version__} does not support Qwen3-VL; '
                f'need >= 4.57. Install into a separate --target dir and prepend it '
                f'to PYTHONPATH, or use vLLM.')
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16).cuda()
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_path)

    def run(self, frames, question, video_path=None):
        from qwen_vl_utils import process_vision_info
        content = [{'type': 'image', 'image': f} for f in frames]
        content.append({'type': 'text', 'text': question})
        messages = [{'role': 'user', 'content': content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs,
                                videos=video_inputs, padding=True,
                                return_tensors='pt').to('cuda:0')
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        trimmed = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]


class InternVL3Backend:
    name = 'internvl3'

    def __init__(self, model_path, max_new_tokens):
        import torch
        from torchvision import transforms
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            trust_remote_code=True).eval().cuda()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False)
        self.image_size = getattr(self.model.config.vision_config, 'image_size', 448)
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size),
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225)),
        ])

    def _pixel_values(self, frames):
        pvs = [self.transform(f) for f in frames]
        return self.torch.stack(pvs).to(self.torch.bfloat16).cuda()

    def run(self, frames, question, video_path=None):
        pixel_values = self._pixel_values(frames)
        gen_cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=False)
        # InternVL multi-image protocol: one <image> placeholder per frame.
        q = '<image>\n' * len(frames) + question
        response = self.model.chat(
            self.tokenizer, pixel_values, q, gen_cfg,
            num_patches_list=[1] * len(frames))
        return response


class Gemma3Backend:
    name = 'gemma3'

    def __init__(self, model_path, max_new_tokens):
        import torch
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Gemma 3 27B-it requires a CUDA GPU with BF16 support')
        gpu = torch.cuda.get_device_properties(0)
        memory_gib = gpu.total_memory / 1024**3
        print(f'[gemma3] GPU: {gpu.name}, {memory_gib:.1f} GiB', flush=True)
        if memory_gib < 74:  # Allow for reserved memory on an 80 GB card.
            raise RuntimeError('Use a single 80 GB-class GPU for Gemma 3 27B-it BF16')

        self.torch = torch
        self.device = torch.device('cuda:0')
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map={'': 0},
            local_files_only=True, use_safetensors=True).eval()

    def run(self, frames, question, video_path=None):
        content = [{'type': 'image'} for _ in frames]
        content.append({'type': 'text', 'text': question})
        text = self.processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=False,
            add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[frames],
                                add_special_tokens=False, do_pan_and_scan=False,
                                return_tensors='pt').to(self.device)
        inputs['pixel_values'] = inputs['pixel_values'].to(self.torch.bfloat16)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        trimmed = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]


class HumanOmniV2Backend:
    name = 'humanomniv2'

    def __init__(self, model_path, max_new_tokens):
        import torch
        from transformers import (Qwen2_5OmniProcessor,
                                  Qwen2_5OmniThinkerForConditionalGeneration)

        self.torch = torch
        self.device = torch.device('cuda:0')
        self.max_new_tokens = max_new_tokens
        self.processor = Qwen2_5OmniProcessor.from_pretrained(
            model_path, local_files_only=True)
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16,
            local_files_only=True).to(self.device).eval()

    def run(self, frames, question, video_path=None):
        from qwen_omni_utils import process_mm_info
        # Frames as still images; optionally the full soundtrack of the video.
        content = [{'type': 'image', 'image': f} for f in frames]
        if video_path and has_audio_stream(video_path):
            content.append({'type': 'audio', 'audio': video_path})
        content.append({'type': 'text', 'text': question})
        msg = {'role': 'user', 'content': content}
        audios, images, videos = process_mm_info([msg], use_audio_in_video=False)
        text = self.processor.apply_chat_template(
            [msg], tokenize=False, add_generation_prompt=True)
        audio_kw = {'audio': audios} if audios else {}
        inputs = self.processor(text=text, images=images, videos=videos,
                                return_tensors='pt', padding=True,
                                use_audio_in_video=False, **audio_kw)
        inputs = {k: v.to(self.device) if isinstance(v, self.torch.Tensor) else v
                  for k, v in inputs.items()}
        with self.torch.inference_mode():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                pad_token_id=self.processor.tokenizer.pad_token_id)
        return self.processor.decode(
            out_ids[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True, clean_up_tokenization_spaces=False)


def build_backend(kind, model_path, max_new_tokens):
    if kind == 'qwen3vl':
        return Qwen3VLBackend(model_path, max_new_tokens)
    if kind == 'internvl3':
        return InternVL3Backend(model_path, max_new_tokens)
    if kind == 'gemma3':
        return Gemma3Backend(model_path, max_new_tokens)
    if kind == 'humanomniv2':
        return HumanOmniV2Backend(model_path, max_new_tokens)
    raise ValueError(kind)


# ── Main ────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True,
                   choices=['qwen3vl', 'internvl3', 'gemma3', 'humanomniv2'])
    p.add_argument('--model_path', required=True)
    p.add_argument('--data_root', default='path/to/ConcatBench')
    p.add_argument('--split_file', default=None)
    p.add_argument('--split_name', default='test')
    p.add_argument('--n_frames', type=int, default=8)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--max_samples', type=int, default=0, help='0 = all')
    p.add_argument('--use_audio', action='store_true',
                   help='also feed the full soundtrack (audio-capable backends only)')
    p.add_argument('--output', required=True)
    args = p.parse_args()

    qa = json.load(open(os.path.join(args.data_root, 'qa_4tag.json'), encoding='utf-8'))
    meta_path = os.path.join(args.data_root, 'meta.json')
    meta_all = json.load(open(meta_path, encoding='utf-8')) if os.path.exists(meta_path) else []

    meta_aligned = meta_all
    if args.split_file:
        split = json.load(open(args.split_file, encoding='utf-8'))
        keep = set(split['splits'][args.split_name])
        has_qidx = bool(qa) and 'qa_index' in qa[0]
        idxs = ([i for i, q in enumerate(qa) if q.get('qa_index', 0) in keep]
                if has_qidx else [i for i in sorted(keep) if i < len(qa)])
        qa = [qa[i] for i in idxs]
        meta_aligned = [meta_all[i] if i < len(meta_all) else {} for i in idxs]
    if args.max_samples:
        qa = qa[:args.max_samples]
        meta_aligned = meta_aligned[:args.max_samples]

    print(f'[{args.model}] {len(qa)} QA | {os.path.basename(args.model_path)} '
          f'| {args.n_frames}f | split={args.split_name}', flush=True)

    backend = build_backend(args.model, args.model_path, args.max_new_tokens)

    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    done = set()
    if os.path.exists(args.output):
        prev = json.load(open(args.output, encoding='utf-8'))
        for r in prev.get('details', []):
            results.append(r)
            if 'idx' in r:
                done.add(r['idx'])
            pt = r.get('problem_type', 'free-form')
            type_stats[pt]['correct'] += r.get('acc', 0)
            type_stats[pt]['total'] += 1
        print(f'Resume: {len(results)} results loaded', flush=True)

    def save():
        n = len(results)
        summary = {
            'model': os.path.basename(args.model_path.rstrip('/')),
            'model_id': os.path.basename(args.model_path.rstrip('/')),
            'model_alias': args.model,
            'mean_accuracy': (sum(r['acc'] for r in results) / n) if n else 0.0,
            'per_problem_type': {pt: {'acc': c['correct'] / c['total'] if c['total'] else 0,
                                      'n': c['total']}
                                 for pt, c in sorted(type_stats.items())},
            'total_samples': n,
            'input_mode_counts': {'frames': n},
            'input_mode': 'frames',
            'video_mode': 'frames',
            'n_frames': args.n_frames,
            'attach_audio': 'full' if args.use_audio else 'none',
            'usage': {},
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        json.dump({'summary': summary, 'details': results},
                  open(args.output, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    t0 = time.time()
    for idx, item in enumerate(qa):
        if idx in done:
            continue
        try:
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs):
                print(f'  [skip] missing video {video_abs}', flush=True)
                continue
            frames, dur = extract_frames(video_abs, args.n_frames)
            meta = meta_aligned[idx] if idx < len(meta_aligned) else {}
            td = meta.get('total_duration') or dur
            question = build_question(item)

            audio_path = None
            if args.use_audio and has_audio_stream(video_abs):
                audio_path = video_abs
            audio_clause = ', with the audio from the video' if audio_path else ''
            prompt = (f'Here are {args.n_frames} frames from a {td:.0f}s '
                      f'video{audio_clause}.\n{question}')

            out = backend.run(frames, prompt, video_path=audio_path)
            pt = item.get('problem_type', 'free-form')
            sol = item.get('solution', '')
            m = re.search(r'<answer>\s*(\S+)\s*</answer>', sol)
            gt = m.group(1).strip().upper() if m else sol.strip()
            pred = extract_letter_set(out) if pt == 'emer_ov_mc' else extract_letter(out)
            if pt == 'judge':
                my = re.search(r'\b(yes|no)\b', out, re.IGNORECASE)
                pred = my.group(1).upper() if my else pred
            acc = answer_acc_normalized(pred, gt, pt)
            type_stats[pt]['correct'] += acc
            type_stats[pt]['total'] += 1
            results.append({'idx': idx, 'video': item['video'], 'problem_type': pt,
                            'gt_answer': gt, 'pred_answer': pred, 'acc': acc,
                            'input_mode': 'frames', 'audio': bool(audio_path),
                            'output': out})
            if len(results) % 10 == 0:
                n = len(results)
                print(f'  [{n}/{len(qa)}] acc={sum(r["acc"] for r in results) / n:.4f} '
                      f'| {time.time() - t0:.0f}s', flush=True)
            save()
        except Exception as e:
            import traceback
            print(f'  [SKIP] idx={idx}: {type(e).__name__}: {e}', flush=True)
            traceback.print_exc()
            continue

    save()
    n = len(results)
    print('=' * 60)
    print(f'{args.model}: n={n} acc={sum(r["acc"] for r in results) / n if n else 0:.4f} '
          f'({time.time() - t0:.0f}s)')
    for pt, c in sorted(type_stats.items()):
        print(f'  {pt}: {c["correct"] / c["total"]:.4f} ({c["total"]})')
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
