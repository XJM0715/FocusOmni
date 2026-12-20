"""Evaluate grid-size and inference component ablations on the fixed ConcatBench split."""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

from bench import DEFAULT_SPLIT, load_concat, use_local_window
from eval_concat import apply_eval_settings, build_question, load_dual
from gridcache import trim_grid_cache
from grid_generator import generate_grid, build_time_mapping, get_video_duration
from eval_core import (extract_tag, extract_segment, answer_acc, seg_iou,
                       _rebuild_cells, run_grid_stage1, run_dense_stage2)

VARIANTS = ('full', 'no_grid', 'no_audio', 'grid2', 'grid4', 'grid5')


def variant_settings(variant):
    """Returns (use_grid, K, use_audio)."""
    if variant == 'full':
        return True, 3, True
    if variant == 'no_grid':
        return False, 3, True
    if variant == 'no_audio':
        return True, 3, False
    if variant in ('grid2', 'grid4', 'grid5'):
        return True, int(variant[-1]), True
    raise SystemExit(f'unknown variant: {variant}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True, choices=VARIANTS)
    p.add_argument('--base_model', required=True)
    p.add_argument('--grid_adapter', required=True)
    p.add_argument('--answer_adapter', required=True)
    p.add_argument('--processor_path', default=None)
    p.add_argument('--data_root', required=True)
    p.add_argument('--split_file', default=DEFAULT_SPLIT, type=Path)
    p.add_argument('--split_name', choices=('train', 'val', 'test'), default='test')
    p.add_argument('--cell_size', type=int, default=340)
    p.add_argument('--max_frames', type=int, default=8)
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--grid_cache', default='grid_cache/ablation')
    p.add_argument('--grid_cache_max', type=int, default=128,
                   help='keep at most this many cached grid images '
                        '(0 = unlimited); oldest are deleted first')
    p.add_argument('--window_policy', choices=('strict', 'recorded'), default='recorded',
                   help='use the archived acceptance rule by default')
    p.add_argument('--output', required=True)
    args = p.parse_args()

    use_grid, K, use_audio = variant_settings(args.variant)
    n_dense = args.max_frames

    qa_data, meta_list, indices = load_concat(
        args.data_root, args.split_file, args.split_name, args.max_samples)

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, processor = load_dual(args.base_model, args.grid_adapter,
                                 args.answer_adapter, args.processor_path,
                                 device)
    apply_eval_settings(processor, args.resolution)
    os.makedirs(args.grid_cache, exist_ok=True)

    print(f'[ablate:{args.variant}] n={len(indices)} grid={K}x{K} '
          f'frames={n_dense} audio={use_audio} res={args.resolution}',
          flush=True)

    results = []
    type_stats = defaultdict(lambda: {'correct': 0.0, 'total': 0})
    ious = []
    n_fallback = 0
    n_missing = 0
    n_grid_new = 0
    n_grid_reused = 0

    from tqdm import tqdm
    for idx in tqdm(indices, desc=f'ablate:{args.variant}'):
        try:
            item = qa_data[idx]
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs):
                n_missing += 1
                continue
            question = build_question(item)
            problem_type = item.get('problem_type', 'free-form')
            gt_answer = extract_tag(item['solution'], 'answer')
            meta = meta_list[idx] if idx < len(meta_list) else {}
            gt_seg = meta.get('asked_segment_interval')
            dur = meta.get('total_duration') or get_video_duration(video_abs)
            data_type = item.get('data_type', 'video')

            # ── Stage 1 (grid adapter), skipped for no_grid ──
            pred_s, pred_e = None, None
            if use_grid:
                stem = os.path.splitext(os.path.basename(video_abs))[0]
                grid_path = os.path.join(args.grid_cache,
                                         f'{stem}_grid{K}x{K}.jpg')
                if not os.path.exists(grid_path):
                    generate_grid(video_abs, K=K, cell_size=args.cell_size,
                                  output_dir=args.grid_cache)
                    n_grid_new += 1
                    trim_grid_cache(args.grid_cache, args.grid_cache_max)
                else:
                    n_grid_reused += 1
                cells = _rebuild_cells(dur, K)
                model.set_adapter('grid')
                s1_output = run_grid_stage1(model, processor, device,
                                            grid_path,
                                            build_time_mapping(cells),
                                            question)
                pred_s, pred_e = extract_segment(s1_output)

            # ── Stage 2 (answer adapter) ──
            model.set_adapter('answer')
            if use_local_window(pred_s, pred_e, dur, args.window_policy):
                stage2_fallback = False
                seg_dur = pred_e - pred_s
                s2_fps = n_dense / seg_dur if seg_dur > 0 else 1.0
                s2_timing = (
                    f'Here is a {data_type} ({dur:.1f}s total). '
                    f'{n_dense} frames are sampled from the identified '
                    f'relevant segment ({pred_s:.1f}s-{pred_e:.1f}s).\n')
                s2_start, s2_end = pred_s, pred_e
            else:
                stage2_fallback = True
                n_fallback += 1
                s2_fps = n_dense / dur if dur > 0 else 0.5
                s2_timing = (f'Here is a {data_type} ({dur:.1f}s total). '
                             f'{n_dense} frames at {s2_fps} fps.\n')
                s2_start, s2_end = None, None

            s2_output = run_dense_stage2(
                model, processor, device, video_abs,
                s2_timing + question, data_type,
                n_dense, s2_fps, max_new_tokens=1024,
                sample_start=s2_start, sample_end=s2_end,
                use_audio=use_audio)
            pred_answer = extract_tag(s2_output, 'answer') or s2_output
            if not use_grid or (args.window_policy == 'recorded' and pred_s is None):
                pred_s, pred_e = extract_segment(s2_output)

            acc = answer_acc(pred_answer, gt_answer, problem_type)
            score_segment = (not use_grid or not stage2_fallback
                             or args.window_policy == "recorded")
            iou = (seg_iou(pred_s, pred_e, *gt_seg)
                   if gt_seg and score_segment and pred_s is not None else 0.0)
            ious.append(iou)
            type_stats[problem_type]['correct'] += acc
            type_stats[problem_type]['total'] += 1
            results.append({
                'qa_index': idx, 'video': item['video'],
                'problem_type': problem_type,
                'gt_answer': gt_answer, 'pred_answer': pred_answer,
                'gt_segment': gt_seg,
                'pred_segment': [pred_s, pred_e] if pred_s is not None else None,
                'answer_acc': acc, 'segment_iou': iou,
                'stage2_fallback': stage2_fallback,
                'output': s2_output[:1000],
            })
        except Exception as exc:
            import traceback
            print(f'  [SKIP] idx={idx}: {type(exc).__name__}: {exc}',
                  flush=True)
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['answer_acc'] for r in results) / n if n else 0.0
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    summary = {
        'config': {'grid_size': K if use_grid else 0, 'frames': n_dense,
                   'audio': use_audio, 'resolution': args.resolution,
                   'split': args.split_name, 'variant': args.variant,
                   'dual_adapter': True,
                   'grid_adapter': os.path.basename(
                       args.grid_adapter.rstrip('/')),
                   'answer_adapter': os.path.basename(
                       args.answer_adapter.rstrip('/')),
                   'fallbacks': n_fallback, 'window_policy': args.window_policy, 'missing_videos': n_missing,
                   'grid_cache_max': args.grid_cache_max,
                   'grids_generated': n_grid_new,
                   'grids_reused': n_grid_reused},
        'mean_answer_accuracy': mean_acc,
        'mean_segment_iou': mean_iou,
        'iou_thresholds': {f'@{t}': (sum(1 for x in ious if x >= t) / len(ious)
                                     if ious else 0.0)
                           for t in (0.3, 0.5, 0.7)},
        'per_problem_type': {
            pt: {'acc': c['correct'] / c['total'] if c['total'] else 0.0,
                 'n': c['total']}
            for pt, c in sorted(type_stats.items())},
        'total_samples': n,
    }

    print(f'\n{"=" * 60}')
    print(f'ABLATION {args.variant.upper()} (n={n} grid={K if use_grid else 0}'
          f'x{K} f={n_dense} audio={use_audio} res={args.resolution})')
    print(f'{"=" * 60}')
    print(f'  Answer accuracy : {mean_acc:.4f}')
    print(f'  Segment IoU     : {mean_iou:.4f}')
    print(f'  Fallbacks       : {n_fallback}/{n} | missing: {n_missing}')
    print(f'  Grids           : {n_grid_new} generated, '
          f'{n_grid_reused} reused (cache_max={args.grid_cache_max})')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'details': results}, f,
                  indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
