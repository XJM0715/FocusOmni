"""
Full ConcatBench eval for external models (uniform 8f, video-only).
Supports: Qwen2.5-Omni, Qwen2.5-VL, Qwen2-VL, VideoLLaMA2 (auto-detect).

Usage:
  python eval_all.py \\
      --model_path /path/to/model \\
      --model_name "Qwen2.5-Omni-7B" \\
      --data_root /path/to/ConcatBench \\
      --output ./results.json
"""

import os, sys, json, re, argparse
from collections import defaultdict
from pathlib import Path

from bench import DEFAULT_SPLIT, load_concat
from eval_open import build_question, extract_letter_set, has_audio_stream

import torch
from tqdm import tqdm

from grid_generator import get_video_duration


def load_model(model_path):
    """Auto-detect and load model + processor."""
    cfg = os.path.join(model_path, "config.json")
    with open(cfg, 'r', encoding='utf-8') as f:
        arch = json.load(f).get("architectures", ["unknown"])[0]
    print(f"  Architecture: {arch}")

    if "omni" in arch.lower():
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True).eval()
        processor = Qwen2_5OmniProcessor.from_pretrained(model_path, use_fast=False, local_files_only=True)
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        if hasattr(processor, 'video_processor'):
            processor.video_processor.max_pixels = 896 * 896
        return model, processor, "omni"

    if "llama" in arch.lower():
        raise ValueError("Use the native VideoLLaMA2 video inference pipeline for this checkpoint")

    # Default: Qwen-VL family
    from transformers import AutoModelForVision2Seq, AutoProcessor
    model = AutoModelForVision2Seq.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto",
        local_files_only=True).eval()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = 896 * 896
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
    return model, processor, "vl"


def run_inference(model, processor, mtype, video_path, question, duration, n_frames,
                  use_audio=False):
    """Run uniform 8f inference with video (+optional audio)."""
    fps = n_frames / duration if duration > 0 else 0.5

    user_content = [
        {"type": "video", "video": video_path, "max_frames": n_frames, "fps": fps},
    ]
    if use_audio and mtype == "omni" and has_audio_stream(video_path):
        user_content.append({"type": "audio", "audio": video_path})
    user_content.append({"type": "text", "text": f"Here is a video ({duration:.0f}s).\n{question}"})
    msg = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant. Answer based on the video."}]},
        {"role": "user", "content": user_content},
    ]
    if mtype == "omni":
        from qwen_omni_utils import process_mm_info
        audios, images, videos = process_mm_info(msg, use_audio_in_video=False)
        text = processor.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, audio=audios, images=images, videos=videos,
                           return_tensors='pt', padding=True, use_audio_in_video=False)
    else:
        from qwen_vl_utils import process_vision_info
        text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(msg)
        inputs = processor(text=[text], images=images, videos=videos,
                           return_tensors='pt', padding=True)

    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    # LLaMA tokenizer: processor IS the tokenizer or wraps it differently
    tok = getattr(processor, 'tokenizer', processor)
    eos_id = getattr(tok, 'eos_token_id', None)
    pad_id = getattr(tok, 'pad_token_id', eos_id)
    generate_kwargs = {"max_new_tokens": 256, "do_sample": False}
    if eos_id is not None:
        generate_kwargs["eos_token_id"] = eos_id
    if pad_id is not None:
        generate_kwargs["pad_token_id"] = pad_id
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **generate_kwargs)
    generated = out_ids[0][inputs['input_ids'].shape[1]:]
    if hasattr(processor, 'batch_decode'):
        return processor.batch_decode([generated], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    else:
        return processor.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def extract_answer(text):
    """Extract answer letter from output."""
    text = text.strip()
    if len(text) == 1 and text.isalpha(): return text.upper()
    m = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if m:
        ans = m.group(1).strip()
        if len(ans) == 1 and ans.isalpha(): return ans.upper()
    letters = re.findall(r'\b([A-E])\b', text)
    if letters: return letters[-1]
    return text[:1].upper() if text else ""


def answer_acc_normalized(pred, gt, problem_type):
    """P0-2 fix: judge = yes/no keyword match; emer_ov_mc = order-insensitive."""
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
        def norm_multi(s):
            return ','.join(sorted(x.strip().upper() for x in s.replace(' ', '').split(',') if x.strip()))
        return 1.0 if norm_multi(pred) == norm_multi(gt) else 0.0
    return 1.0 if pred.upper() == gt.upper() else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='Unknown')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--use_audio', action='store_true',
                        help='Enable audio input (Qwen2.5-Omni only)')
    parser.add_argument('--output', type=str, default='./results.json')
    parser.add_argument('--split_file', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--split_name', type=str, default='test',
                        choices=['train', 'val', 'test'])
    args = parser.parse_args()

    all_qa, metadata, idxs = load_concat(
        args.data_root, args.split_file, args.split_name, args.max_samples)
    qa_data = [all_qa[idx] for idx in idxs]
    meta_list = [metadata[idx] for idx in idxs]
    print(f'Loading: {args.model_name}')
    model, processor, mtype = load_model(args.model_path)

    print(f'Samples: {len(qa_data)}  |  f={args.max_frames}')

    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

    for idx, item in enumerate(tqdm(qa_data, desc=args.model_name)):
        try:
            problem_type = item.get('problem_type', 'free-form')
            meta = meta_list[idx] if idx < len(meta_list) else {}
            total_duration = meta.get('total_duration', None)
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs): continue

            sol = item.get('solution', '')
            m = re.search(r'<answer>\s*(\S+)\s*</answer>', sol)
            gt = m.group(1).strip().upper() if m else sol.strip()

            question = build_question(item)

            dur = total_duration if total_duration else get_video_duration(video_abs)
            output = run_inference(model, processor, mtype, video_abs, question, dur,
                                    args.max_frames, use_audio=args.use_audio)
            pred = extract_letter_set(output) if problem_type == 'emer_ov_mc' else extract_answer(output)
            if problem_type == 'judge':
                m_yn = re.search(r'\b(yes|no)\b', output, re.IGNORECASE)
                pred = m_yn.group(1).upper() if m_yn else pred
            acc = answer_acc_normalized(pred, gt, problem_type)

            type_stats[problem_type]['correct'] += acc
            type_stats[problem_type]['total'] += 1

            results.append({
                'qa_index': idxs[idx],
                'video': item['video'], 'problem_type': problem_type,
                'gt_answer': gt, 'pred_answer': pred, 'acc': acc,
                'output': output[:200],
            })
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {e}')
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0

    print(f'\n{"="*60}')
    print(f'{args.model_name} (n={n} f={args.max_frames})')
    print(f'{"="*60}')
    print(f'Mean accuracy : {mean_acc:.4f}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.4f} ({c["correct"]}/{c["total"]})')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': {
            'model': args.model_name, 'frames': args.max_frames,
            'mean_accuracy': mean_acc,
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0, 'n': c['total']}
                                 for pt, c in type_stats.items()},
            'total_samples': n,
        }, 'details': results}, f, indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
