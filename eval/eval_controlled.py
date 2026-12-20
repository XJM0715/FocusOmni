"""Evaluate the answer adapter with prescribed-IoU evidence windows on ConcatBench."""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

from bench import DEFAULT_SPLIT, load_concat
from eval_concat import apply_eval_settings, build_question, load_answer
from eval_core import extract_tag, answer_acc, seg_iou, run_dense_stage2
from grid_generator import get_video_duration  # noqa: E402

IOU_TARGETS = [0.0, 0.3, 0.6, 0.9]


def construct_segment(gs, ge, video_dur, target_iou):
    """Construct [ps, pe] with IoU(ps, pe, gs, ge) ~= target_iou.

    Equal-duration shift: keep |ps, pe| = d = ge - gs and shift by
    s = d * (1 - t) / (1 + t), which yields IoU = t exactly.
    For t = 0 the segment is shifted by the full duration (disjoint).
    (Copied from focusomni_experiments/fixed_iou/eval_fixed_iou.py.)
    """
    d = ge - gs
    if d <= 0 or video_dur <= 0:
        return None
    if target_iou <= 0:
        if gs + 2 * d <= video_dur:
            ps, pe = gs + d, gs + 2 * d
        elif gs - d >= 0:
            ps, pe = gs - d, gs
        else:
            ps, pe = 0.0, d
    else:
        s = d * (1.0 - target_iou) / (1.0 + target_iou)
        if gs + s + d <= video_dur:
            ps = gs + s
        elif gs - s >= 0:
            ps = gs - s
        else:
            ps = gs + min(s, max(video_dur - d, 0.0))
        pe = ps + d
    return ps, pe


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base_model', required=True)
    p.add_argument('--answer_adapter', required=True)
    p.add_argument('--grid_adapter', default=None,
                   help='accepted for symmetry with the dual eval; unused '
                        '(Stage 1 is replaced by the prescribed window)')
    p.add_argument('--processor_path', default=None)
    p.add_argument('--data_root', required=True)
    p.add_argument('--split_file', default=DEFAULT_SPLIT, type=Path)
    p.add_argument('--split_name', choices=('train', 'val', 'test'), default='test')
    p.add_argument('--max_frames', type=int, default=8)
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--use_audio', action='store_true', default=True)
    p.add_argument('--no_audio', dest='use_audio', action='store_false')
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--output', required=True)
    args = p.parse_args()

    n_dense = args.max_frames
    qa_data, meta_list, indices = load_concat(
        args.data_root, args.split_file, args.split_name, args.max_samples)

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, processor = load_answer(args.base_model, args.answer_adapter,
                                 args.processor_path, device)
    apply_eval_settings(processor, args.resolution)

    print(f'[controlled] n={len(indices)} x {len(IOU_TARGETS)} targets, '
          f'frames={n_dense} audio={args.use_audio} res={args.resolution}',
          flush=True)

    results = []
    acc_by_iou = defaultdict(lambda: {'correct': 0.0, 'total': 0})
    type_by_iou = defaultdict(
        lambda: defaultdict(lambda: {'correct': 0.0, 'total': 0}))
    n_skipped = 0
    n_missing = 0

    from tqdm import tqdm
    for idx in tqdm(indices, desc='controlled'):
        try:
            item = qa_data[idx]
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs):
                n_missing += 1
                continue
            meta = meta_list[idx] if idx < len(meta_list) else {}
            gt_seg = meta.get('asked_segment_interval')
            if not gt_seg:
                n_skipped += 1
                continue
            gs, ge = float(gt_seg[0]), float(gt_seg[1])
            gt_answer = extract_tag(item['solution'], 'answer')
            problem_type = item.get('problem_type', 'free-form')
            data_type = item.get('data_type', 'video')
            dur = meta.get('total_duration') or get_video_duration(video_abs)
            question = build_question(item)

            for t in IOU_TARGETS:
                seg = construct_segment(gs, ge, dur, t)
                if seg is None:
                    n_skipped += 1
                    continue
                ps, pe = seg
                actual_iou = seg_iou(ps, pe, gs, ge)
                if abs(actual_iou - t) > 0.02 and not (t == 0.0 and
                                                       actual_iou < 0.01):
                    n_skipped += 1
                    continue

                seg_dur = pe - ps
                s2_fps = n_dense / seg_dur if seg_dur > 0 else 1.0
                s2_timing = (
                    f'Here is a {data_type} ({dur:.1f}s total). '
                    f'{n_dense} frames are sampled from the identified '
                    f'relevant segment ({ps:.1f}s-{pe:.1f}s).\n')
                s2_output = run_dense_stage2(
                    model, processor, device, video_abs,
                    s2_timing + question, data_type,
                    n_dense, s2_fps, max_new_tokens=1024,
                    sample_start=ps, sample_end=pe,
                    use_audio=args.use_audio)
                pred_answer = extract_tag(s2_output, 'answer') or s2_output
                acc = answer_acc(pred_answer, gt_answer, problem_type)

                acc_by_iou[t]['correct'] += acc
                acc_by_iou[t]['total'] += 1
                type_by_iou[t][problem_type]['correct'] += acc
                type_by_iou[t][problem_type]['total'] += 1
                results.append({
                    'qa_index': idx, 'video': item['video'],
                    'problem_type': problem_type,
                    'gt_answer': gt_answer, 'pred_answer': pred_answer,
                    'gt_segment': [gs, ge], 'pred_segment': [ps, pe],
                    'iou_target': t, 'actual_iou': round(actual_iou, 4),
                    'answer_acc': acc, 'output': s2_output[:1000],
                })
        except Exception as exc:
            import traceback
            print(f'  [SKIP] idx={idx}: {type(exc).__name__}: {exc}',
                  flush=True)
            traceback.print_exc()
            continue

    n = len(results)
    summary_acc = {}
    print(f'\n{"=" * 60}')
    print(f'CONTROLLED LOCALIZATION (dual adapter, n_runs={n}, '
          f'{len(indices)} questions x {len(IOU_TARGETS)} targets)')
    print(f'{"=" * 60}')
    print(f'{"gamma":>8} {"Acc (%)":>10} {"n":>6}')
    for t in IOU_TARGETS:
        c = acc_by_iou[t]['correct']
        tot = acc_by_iou[t]['total']
        a = c / tot if tot else 0.0
        summary_acc[str(t)] = a
        print(f'{t:>8.1f} {a * 100:>10.2f} {tot:>6}')
    print(f'Skipped: {n_skipped} | missing videos: {n_missing}')

    summary = {
        'config': {'frames': n_dense, 'resolution': args.resolution,
                   'audio': args.use_audio, 'split': args.split_name,
                   'iou_targets': IOU_TARGETS, 'skip_grid': True,
                   'dual_adapter': True,
                   'answer_adapter': os.path.basename(
                       args.answer_adapter.rstrip('/')),
                   'grid_adapter': os.path.basename(
                       (args.grid_adapter or '').rstrip('/'))},
        'acc_by_iou': summary_acc,
        'per_problem_type': {
            str(t): {pt: {'acc': c['correct'] / c['total'] if c['total'] else 0.0,
                          'n': c['total']}
                     for pt, c in types.items()}
            for t, types in type_by_iou.items()},
        'n_runs': n, 'n_samples': len(indices),
        'skipped': n_skipped, 'missing_videos': n_missing,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'details': results}, f,
                  indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
