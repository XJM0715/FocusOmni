"""
Generic two-stage eval for single-video datasets.
Supports: IntentBench, WorldSense, DailyOmni (and any similar format).

Stage 1: Grid image → predict <segment>
Stage 2: Dense frames within segment → answer

Usage:
  python eval_generic.py \\
      --model_path /path/to/FocusOmni \\
      --data_root /path/to/dataset \\
      --data_format intentbench|worldsense|dailyomni \\
      --grid_size 3 --max_frames 8 \\
      [--no_grid] \\
      --output ./results.json
"""

import os, sys, json, re, argparse, glob
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_generator import generate_grid, build_time_mapping, get_video_duration
from eval_core import (
    extract_tag, extract_segment, answer_acc, _rebuild_cells,
    TYPE_HINTS, run_grid_stage1, run_dense_stage2,
)


# ── Dataset loaders ──────────────────────────────────────────────────

def _build_answer(item):
    """Normalize answer to short letter format used by all datasets."""
    ans = item.get("answer") or item.get("Answer") or item.get("solution", "")
    ans = str(ans).strip()
    # Extract letter from common formats: "A", "<answer>A</answer>", etc.
    m = re.search(r'<answer>\s*(\S+)\s*</answer>', ans)
    if m: ans = m.group(1).strip()
    # If it's a single letter, return uppercase
    if len(ans) == 1 and ans.isalpha():
        return ans.upper()
    return ans


def _build_options(item):
    opts = item.get("options") or item.get("candidates") or item.get("Choice") or item.get("choice") or []
    if isinstance(opts, dict):
        opts = [f"{k}. {v}" for k, v in opts.items()]
    return [str(o).strip() for o in opts]


def _find_json(data_root, *candidates):
    """Find first existing JSON file from candidates list, then try glob."""
    for name in candidates:
        p = os.path.join(data_root, name)
        if os.path.exists(p):
            return p
    # Last resort: any .json file
    jsons = glob.glob(os.path.join(data_root, "*.json"))
    if jsons:
        return jsons[0]
    raise FileNotFoundError(f"No JSON found in {data_root}. Tried: {candidates}")


def load_dataset(data_root, fmt):
    """Load records from a dataset directory. Returns list of dicts with keys:
    video_path, question, answer, options, problem_type
    """
    records = []

    if fmt == "intentbench":
        qa_path = _find_json(data_root, "qa.json")
        with open(qa_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # IntentBench videos may be in 'videos/' or directly in data_root
        video_root = os.path.join(data_root, "videos")
        if not os.path.isdir(video_root):
            video_root = data_root
        for item in data:
            video_rel = item.get("video") or item.get("path", "")
            # Handle both relative and absolute paths
            video_abs = video_rel if os.path.isabs(video_rel) else os.path.join(video_root, video_rel)
            records.append({
                "video_path": video_abs,
                "question": item.get("problem", ""),
                "answer": _build_answer(item),
                "options": _build_options(item),
                "problem_type": item.get("problem_type", "video"),
            })

    elif fmt == "worldsense":
        qa_path = _find_json(data_root, "qa_think.json", "qa.json")
        with open(qa_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        video_root = os.path.join(data_root, "videos")
        if not os.path.isdir(video_root):
            video_root = data_root
        for video_id, item in data.items():
            if not isinstance(item, dict):
                continue
            video_file = f"{video_id}.mp4"
            video_abs = os.path.join(video_root, video_file)
            i = 0
            while True:
                task = item.get(f"task{i}")
                if not task: break
                records.append({
                    "video_path": video_abs,
                    "question": task.get("question", ""),
                    "answer": _build_answer(task),
                    "options": task.get("candidates", []),
                    "problem_type": task.get("task_type", task.get("task_domain", "video")),
                })
                i += 1

    elif fmt == "dailyomni":
        qa_path = _find_json(data_root, "qa_think.json", "qa.json")
        with open(qa_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        video_root = os.path.join(data_root, "videos")
        if not os.path.isdir(video_root):
            video_root = data_root
        for item in data:
            if not isinstance(item, dict): continue
            video_id = item.get("video_id", "")
            video_file = f"{video_id}/{video_id}_video.mp4"
            video_abs = os.path.join(video_root, video_file)
            records.append({
                "video_path": video_abs,
                "question": item.get("Question", ""),
                "answer": _build_answer(item),
                "options": item.get("Choice", []),
                "problem_type": item.get("Type", item.get("problem_type", "video")),
            })

    else:
        raise ValueError(f"Unknown data_format: {fmt}. Use intentbench|worldsense|dailyomni")

    return records


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--data_format', type=str, required=True,
                        choices=['intentbench', 'worldsense', 'dailyomni'])
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--resolution', type=int, default=896)
    parser.add_argument('--grid_size', type=int, default=3)
    parser.add_argument('--cell_size', type=int, default=340)
    parser.add_argument('--no_grid', action='store_true')
    parser.add_argument('--use_audio', action='store_true',
                        help='Enable audio processing (FocusOmni = Omni model)')
    parser.add_argument('--output', type=str, default='./results.json')
    args = parser.parse_args()

    device = torch.device('cuda'); dtype = torch.bfloat16
    K = 0 if args.no_grid else args.grid_size; res = args.resolution; n_dense = args.max_frames
    use_adaptive = not args.no_grid

    print(f'Loading: {args.model_path}')
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, local_files_only=True).to(device).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path, use_fast=False, local_files_only=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = res * res
        processor.video_processor.size = {"shortest_edge": res}
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {"shortest_edge": 448}

    all_items = load_dataset(args.data_root, args.data_format)
    if args.max_samples: all_items = all_items[:args.max_samples]
    print(f'Samples: {len(all_items)}  |  grid={K}x{K}  |  '
          f'f={n_dense}  |  format={args.data_format}  |  res={res}²')

    results = []; type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    grid_cache = "grid_cache"; os.makedirs(grid_cache, exist_ok=True)

    for idx, item in enumerate(tqdm(all_items, desc=f'FocusOmni-{args.data_format}')):
        try:
            video_abs = item['video_path']
            question = item['question']
            gt_answer = item['answer']
            problem_type = item.get('problem_type', 'free-form')
            options = item.get('options', [])
            data_type = "video"

            if not os.path.exists(video_abs):
                continue

            # Build question
            if options:
                q_text = question + ' Options:\n' + '\n'.join(options)
            else:
                q_text = question
            q_text += ' ' + TYPE_HINTS.get(problem_type,
                'Please provide your text answer within the <answer> </answer> tags.')

            vid_dur = get_video_duration(video_abs)

            # ── Stage 1 ──
            pred_s, pred_e = None, None
            if K > 0:
                vid_basename = os.path.splitext(os.path.basename(video_abs))[0]
                grid_path = os.path.join(grid_cache, f"{vid_basename}_grid{K}x{K}.jpg")
                if not os.path.exists(grid_path):
                    generate_grid(video_abs, K=K, cell_size=args.cell_size, output_dir=grid_cache)
                cells = _rebuild_cells(vid_dur, K)

                s1_output = run_grid_stage1(model, processor, device, grid_path,
                                             build_time_mapping(cells), q_text)
                pred_s, pred_e = extract_segment(s1_output)
            else:
                # Baseline: fixed fps=1.0, uniform
                s2_fps = 1.0; s2_nf = n_dense; s2_start, s2_end = None, None
                s2_prefix = (f"Here is a {data_type} ({vid_dur:.1f}s total). "
                             f"{n_dense}f at 1 fps.\n")

            # ── Stage 2 ──
            if K > 0 and pred_s is not None and pred_e is not None and pred_e > pred_s:
                seg_dur = pred_e - pred_s
                s2_fps = (n_dense / seg_dur if seg_dur > 0 else 1.0) if use_adaptive else 1.0
                s2_nf = n_dense; s2_start, s2_end = pred_s, pred_e
                s2_prefix = (f"Here is a {data_type} ({vid_dur:.1f}s total). "
                             f"{n_dense}f from segment ({pred_s:.1f}s-{pred_e:.1f}s).\n")
            elif K > 0:
                s2_fps = (n_dense / vid_dur if vid_dur > 0 else 0.5) if use_adaptive else 1.0
                s2_nf = n_dense; s2_start, s2_end = None, None
                s2_prefix = (f"Here is a {data_type} ({vid_dur:.1f}s total). "
                             f"{n_dense}f {'adaptively' if use_adaptive else 'at 1 fps'}.\n")
            # baseline: fps already set above

            s2_output = run_dense_stage2(
                model, processor, device, video_abs,
                s2_prefix + q_text, data_type,
                s2_nf, s2_fps, max_new_tokens=512,
                sample_start=s2_start, sample_end=s2_end,
                use_audio=args.use_audio)

            pred_answer = extract_tag(s2_output, 'answer') or s2_output
            acc = answer_acc(pred_answer, gt_answer, problem_type)
            type_stats[problem_type]['correct'] += acc
            type_stats[problem_type]['total'] += 1

            results.append({
                'video': os.path.basename(video_abs),
                'problem_type': problem_type, 'gt_answer': gt_answer,
                'pred_answer': pred_answer, 'acc': acc,
            })
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {type(e).__name__}: {e}')
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0

    print(f'\n{"="*60}')
    print(f'FOCUSOMNI {args.data_format.upper()} (n={n} grid={K}x{K} f={n_dense})')
    print(f'{"="*60}')
    print(f'Mean accuracy : {mean_acc:.4f}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.3f} ({c["correct"]}/{c["total"]})')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': {
            'config': {'grid_size': K, 'frames': n_dense, 'resolution': res, 'format': args.data_format},
            'mean_accuracy': mean_acc,
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0, 'n': c['total']}
                                 for pt, c in type_stats.items()},
            'total_samples': n,
        }, 'details': results}, f, indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
