"""
FocusOmni on ConcatBench — two-stage grid-based temporal grounding.

Stage 1: K×K grid image → visual search → <segment>start-end</segment>
Stage 2: dense frames within segment → full 4-tag output (audio optional)

Usage:
  python eval_concat.py \
      --model_path /path/to/FocusOmni \
      --data_root /path/to/ConcatBench \
      --grid_size 3 --max_frames 8 \
      [--use_audio] [--refine] \
      --output ./results.json
"""

import os, sys, json, argparse
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_generator import generate_grid, build_time_mapping, get_video_duration
from eval_core import (
    extract_tag, extract_segment, answer_acc, seg_iou, _rebuild_cells,
    TYPE_HINTS, run_grid_stage1, run_video_stage1, run_dense_stage2,
    get_video_info,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_root', type=str,
                        default='path/to/data/ConcatBench')
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--resolution', type=int, default=896)
    parser.add_argument('--grid_size', type=int, default=3)
    parser.add_argument('--cell_size', type=int, default=340)
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--use_audio', action='store_true')
    parser.add_argument('--no_grid', action='store_true',
                        help='Skip grid → uniform sampling baseline')
    parser.add_argument('--s1_only', action='store_true',
                        help='Stage 1 only (grid segment prediction, no Stage 2 answer)')
    parser.add_argument('--output', type=str, default='./results.json')
    args = parser.parse_args()

    device = torch.device('cuda'); dtype = torch.bfloat16
    K = 0 if args.no_grid else args.grid_size; res = args.resolution; n_dense = args.max_frames
    # Adaptive FPS (fps=N/duration) is FocusOmni's innovation; baseline uses fixed fps=1.0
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

    # Load data
    qa_path = os.path.join(args.data_root, 'qa_4tag.json')
    meta_path = os.path.join(args.data_root, 'meta.json')
    with open(qa_path, 'r', encoding='utf-8') as f: qa_data = json.load(f)
    meta_list = []
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f: meta_list = json.load(f)
    if args.max_samples: qa_data = qa_data[:args.max_samples]; meta_list = meta_list[:args.max_samples]
    print(f'Samples: {len(qa_data)}  |  grid={K}x{K}  |  '
          f'stage2={n_dense}f  |  audio={args.use_audio}  |  refine={args.refine}  |  res={res}²')

    results = []; type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    all_ious = []; fallback_count = 0
    grid_cache = "grid_cache"; os.makedirs(grid_cache, exist_ok=True)

    for idx, item in enumerate(tqdm(qa_data, desc='FocusOmni-Concat')):
        try:
            gt_answer = extract_tag(item['solution'], 'answer')
            problem_type = item.get('problem_type', 'free-form')
            meta = meta_list[idx] if idx < len(meta_list) else {}
            gt_seg = meta.get('asked_segment_interval')
            total_duration = meta.get('total_duration', None)
            video_abs = os.path.join(args.data_root, item['video'])
            data_type = item.get('data_type', 'video')

            # Build question: every option-bearing type gets its options.
            # (Event Sequence / AV Event Alignment / Context understanding /
            #  Reasoning / Inference / Comparative also carry options.)
            opts = item.get('options') or []
            if opts:
                question = item['problem'] + ' Options:\n'
                for op in opts: question += op + '\n'
                hint_key = 'emer_ov_mc' if problem_type == 'emer_ov_mc' else 'multiple choice'
            else:
                question = item['problem']
                hint_key = problem_type
            full_question = question + TYPE_HINTS.get(hint_key,
                ' Please provide your text answer within the <answer> </answer> tags.')

            vid_dur = total_duration if total_duration else get_video_duration(video_abs)

            # ── Stage 1: Grid visual search OR video sparse (baseline) ──
            pred_s, pred_e = None, None
            if K > 0:
                # ── FocusOmni: Grid-based Stage 1 ──
                vid_basename = os.path.splitext(os.path.basename(item['video']))[0]
                grid_path1 = os.path.join(grid_cache, f"{vid_basename}_grid{K}x{K}.jpg")
                if not os.path.exists(grid_path1):
                    generate_grid(video_abs, K=K, cell_size=args.cell_size, output_dir=grid_cache)
                cells1 = _rebuild_cells(vid_dur, K)

                s1_output = run_grid_stage1(
                    model, processor, device, grid_path1,
                    build_time_mapping(cells1), full_question)
                pred_s, pred_e = extract_segment(s1_output)

                # Iterative refinement
                if (args.refine and vid_dur > 60
                        and pred_s is not None and pred_e is not None
                        and pred_e - pred_s > 10):
                    refine_key = f"{vid_basename}_grid{K}x{K}_r{pred_s:.0f}_{pred_e:.0f}"
                    grid_path2 = os.path.join(grid_cache, f"{refine_key}.jpg")
                    if not os.path.exists(grid_path2):
                        generate_grid(video_abs, K=K, cell_size=args.cell_size,
                                      output_dir=grid_cache, time_start=pred_s, time_end=pred_e)
                    cells2 = _rebuild_cells(pred_e - pred_s, K, offset=pred_s)
                    refine_q = (
                        f"The relevant event was found between {pred_s:.0f}s-{pred_e:.0f}s. "
                        f"Zoomed-in grid:\n\n{build_time_mapping(cells2)}\n\n"
                        f"Pinpoint the exact segment: {full_question}")
                    s1_refined = run_grid_stage1(model, processor, device, grid_path2,
                                                  build_time_mapping(cells2), refine_q)
                    refined_s, refined_e = extract_segment(s1_refined)
                    if refined_s is not None: pred_s, pred_e = refined_s, refined_e
            elif args.no_grid:
                # ── Baseline: Video-based two-stage with FIXED fps=1.0 ──
                # Fixed FPS (not adaptive) — this is the standard HumanOmniV2 setting.
                # Adaptive FPS (fps=N/duration) is FocusOmni's innovation.
                s1_frames = max(2, n_dense // 2)
                s1_fps = 1.0
                s1_timing = (
                    f"Here is a {data_type} ({vid_dur:.1f}s total). "
                    f"{s1_frames} frames are sampled at 1 fps.\n"
                )
                s1_output = run_video_stage1(
                    model, processor, device, video_abs,
                    s1_timing + full_question, data_type,
                    s1_frames, s1_fps, max_new_tokens=256,
                    use_audio=args.use_audio)
                pred_s, pred_e = extract_segment(s1_output)

            # ── Stage 2 (skip if --s1_only) ──
            if args.s1_only:
                s2_output = ""
                pred_answer = ""
                stage2_fallback = (pred_s is None)
                if stage2_fallback: fallback_count += 1
                s2_start = s2_end = None
            else:
                stage2_fallback = False
                if pred_s is not None and pred_e is not None and pred_e > pred_s and n_dense > 0:
                    seg_dur = pred_e - pred_s
                    if use_adaptive:
                        s2_fps = n_dense / seg_dur if seg_dur > 0 else 1.0
                        s2_timing = (
                            f"Here is a {data_type} ({vid_dur:.1f}s total). "
                            f"{n_dense} frames are sampled from the identified "
                            f"relevant segment ({pred_s:.1f}s-{pred_e:.1f}s).\n")
                    else:
                        s2_fps = 1.0
                        s2_timing = (
                            f"Here is a {data_type} ({vid_dur:.1f}s total). "
                            f"{n_dense} frames are sampled at 1 fps "
                            f"from segment ({pred_s:.1f}s-{pred_e:.1f}s).\n")
                    s2_nf = n_dense; s2_start, s2_end = pred_s, pred_e
                else:
                    stage2_fallback = True; fallback_count += 1
                    if use_adaptive:
                        s2_fps = args.max_frames / vid_dur if vid_dur > 0 else 0.5
                    else:
                        s2_fps = 1.0
                    s2_nf = args.max_frames; s2_start, s2_end = None, None
                    s2_timing = (
                        f"Here is a {data_type} ({vid_dur:.1f}s total). "
                        f"{args.max_frames} frames at {s2_fps} fps.\n")

                s2_output = run_dense_stage2(
                    model, processor, device, video_abs,
                    s2_timing + full_question, data_type,
                    s2_nf, s2_fps, max_new_tokens=1024,
                    sample_start=s2_start, sample_end=s2_end,
                    use_audio=args.use_audio)
                pred_answer = extract_tag(s2_output, 'answer') or s2_output
                if pred_s is None: pred_s, pred_e = extract_segment(s2_output)
            acc = answer_acc(pred_answer, gt_answer, problem_type)
            iou = (seg_iou(pred_s, pred_e, gt_seg[0], gt_seg[1])
                   if gt_seg and pred_s is not None else 0.0)
            all_ious.append(iou)
            type_stats[problem_type]['correct'] += acc
            type_stats[problem_type]['total'] += 1

            results.append({
                'video': item['video'], 'problem': item['problem'][:120],
                'problem_type': problem_type, 'gt_answer': gt_answer,
                'pred_answer': pred_answer, 'gt_segment': gt_seg,
                'pred_segment': (pred_s, pred_e) if pred_s else None,
                'answer_acc': acc, 'segment_iou': iou,
                'stage2_fallback': stage2_fallback, 'output': s2_output,
            })
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {type(e).__name__}: {e}')
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['answer_acc'] for r in results) / n if n else 0
    mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0

    print(f'\n{"="*60}')
    print(f'FOCUSOMNI CONCAT (n={n} grid={K}x{K} f={n_dense} audio={args.use_audio} refine={args.refine})')
    print(f'{"="*60}')
    print(f'Answer accuracy : {mean_acc:.4f}')
    print(f'Segment IoU     : {mean_iou:.4f}')
    if all_ious:
        for th in [0.3, 0.5, 0.7]:
            print(f'IoU@{th}          : {sum(1 for x in all_ious if x>=th)/len(all_ious):.4f}')
    print(f'Fallbacks       : {fallback_count}/{n}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.3f} ({c["correct"]}/{c["total"]})')

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': {
            'config': {'grid_size': K, 'frames': n_dense, 'audio': args.use_audio,
                       'refine': args.refine, 'resolution': res, 'fallbacks': fallback_count},
            'mean_answer_accuracy': mean_acc, 'mean_segment_iou': mean_iou,
            'iou_thresholds': {f'@0.{int(t*10)}': sum(1 for x in all_ious if x>=t)/len(all_ious) if all_ious else 0
                               for t in [0.3, 0.5, 0.7]},
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0, 'n': c['total']}
                                 for pt, c in type_stats.items()},
            'total_samples': n,
        }, 'details': results}, f, indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
