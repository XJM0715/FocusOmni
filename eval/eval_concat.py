"""Evaluate FocusOmni on ConcatBench using a shared base and two LoRA adapters."""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

from bench import DEFAULT_SPLIT, load_concat, use_local_window

from grid_generator import generate_grid, build_time_mapping, get_video_duration  # noqa: E402
from eval_core import (  # noqa: E402
    extract_tag, extract_segment, answer_acc, seg_iou, _rebuild_cells,
    TYPE_HINTS, run_grid_stage1, run_dense_stage2,
)


def load_answer(base_model, answer_adapter, processor_path, device):
    import torch
    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    from peft import PeftModel
    print(f'Loading base: {base_model}', flush=True)
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, local_files_only=True)
    print(f'Loading answer adapter: {answer_adapter}', flush=True)
    model = PeftModel.from_pretrained(base, answer_adapter, adapter_name='answer')
    model = model.to(device).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(
        processor_path or base_model, use_fast=False, local_files_only=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def load_dual(base_model, grid_adapter, answer_adapter, processor_path, device):
    model, processor = load_answer(base_model, answer_adapter, processor_path, device)
    print(f'Loading grid adapter: {grid_adapter}', flush=True)
    model.load_adapter(grid_adapter, adapter_name='grid', is_trainable=False)
    return model.eval(), processor


def snapshot(processor):
    snap = {}
    vp = getattr(processor, 'video_processor', None)
    if vp is not None:
        snap['video'] = (vp.max_pixels, vp.size)
    ip = getattr(processor, 'image_processor', None)
    if ip is not None:
        snap['image'] = (ip.max_pixels, ip.size)
    return snap


def apply_eval_settings(processor, res):
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = res * res
        processor.video_processor.size = {'shortest_edge': res}
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {'shortest_edge': 448}


def restore(processor, snap):
    vp = getattr(processor, 'video_processor', None)
    if vp is not None and 'video' in snap:
        vp.max_pixels, vp.size = snap['video']
    ip = getattr(processor, 'image_processor', None)
    if ip is not None and 'image' in snap:
        ip.max_pixels, ip.size = snap['image']


def build_question(item):
    pt = item.get('problem_type', 'free-form')
    opts = item.get('options') or []
    if opts:
        q = item['problem'] + ' Options:\n' + '\n'.join(opts)
        hint = TYPE_HINTS['emer_ov_mc'] if pt == 'emer_ov_mc' else TYPE_HINTS['multiple choice']
    elif pt == 'judge':
        q = item['problem']
        hint = TYPE_HINTS['judge']
    else:
        q = item['problem']
        hint = TYPE_HINTS.get(pt, ' Please provide your text answer within the <answer> </answer> tags.')
    return q + hint


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base_model', required=True)
    p.add_argument('--grid_adapter', required=True)
    p.add_argument('--answer_adapter', required=True)
    p.add_argument('--processor_path', default=None)
    p.add_argument('--data_root', required=True)
    p.add_argument('--split_file', default=DEFAULT_SPLIT, type=Path)
    p.add_argument('--split_name', choices=('train', 'val', 'test'), default='test')
    p.add_argument('--grid_size', type=int, default=3)
    p.add_argument('--cell_size', type=int, default=340)
    p.add_argument('--max_frames', type=int, default=8)
    p.add_argument('--resolution', type=int, default=896)
    p.add_argument('--use_audio', action='store_true')
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--grid_cache', default='grid_cache/concat')
    p.add_argument('--window_policy', choices=('strict', 'recorded'), default='recorded',
                   help='use the archived acceptance rule by default')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if args.max_frames < 2:
        p.error('--max_frames must be at least 2')

    qa, meta_list, indices = load_concat(
        args.data_root, args.split_file, args.split_name, args.max_samples)

    import torch
    from tqdm import tqdm
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, processor = load_dual(args.base_model, args.grid_adapter,
                                 args.answer_adapter, args.processor_path, device)
    snap = snapshot(processor)
    apply_eval_settings(processor, args.resolution)
    os.makedirs(args.grid_cache, exist_ok=True)

    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    ious = []
    n_fallback = 0

    for idx, qa_index in enumerate(tqdm(indices, desc='FocusOmni')):
        item = qa[qa_index]
        try:
            video = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video):
                continue
            meta = meta_list[qa_index]
            gt_seg = meta.get('asked_segment_interval')
            dur = meta.get('total_duration') or get_video_duration(video)
            question = build_question(item)
            pt = item.get('problem_type', 'free-form')
            stem = os.path.splitext(os.path.basename(video))[0]

            grid = os.path.join(args.grid_cache,
                                f'{stem}_grid{args.grid_size}x{args.grid_size}.jpg')
            if not os.path.exists(grid):
                generate_grid(video, K=args.grid_size, cell_size=args.cell_size,
                              output_dir=args.grid_cache)
            cells = _rebuild_cells(dur, args.grid_size)

            # ── Stage 1 with the grid adapter ──
            model.set_adapter('grid')
            out1 = run_grid_stage1(model, processor, device, grid,
                                   build_time_mapping(cells), question)
            s, e = extract_segment(out1)

            # ── Stage 2 with the answer adapter ──
            model.set_adapter('answer')
            if use_local_window(s, e, dur, args.window_policy):
                seg = e - s
                fps = args.max_frames / seg if seg > 0 else 1.0
                timing = (f'Here is a video ({dur:.1f}s total). {args.max_frames} '
                          f'frames are sampled from the identified relevant segment '
                          f'({s:.1f}s-{e:.1f}s).\n')
                start, end = s, e
            else:
                n_fallback += 1
                fps = args.max_frames / dur if dur > 0 else 0.5
                timing = (f'Here is a video ({dur:.1f}s total). {args.max_frames} '
                          f'frames at {fps:.2f} fps.\n')
                start, end = None, None

            out = run_dense_stage2(
                model, processor, device, video, timing + question,
                item.get('data_type', 'video'), args.max_frames, fps,
                max_new_tokens=1024, sample_start=start, sample_end=end,
                use_audio=args.use_audio)

            pred = extract_tag(out, 'answer') or out
            gt = extract_tag(item['solution'], 'answer')
            acc = answer_acc(pred, gt, pt)
            iou = (seg_iou(s, e, *gt_seg)
                   if gt_seg and start is not None else 0.0)
            ious.append(iou)
            type_stats[pt]['correct'] += acc
            type_stats[pt]['total'] += 1
            results.append({
                'idx': idx, 'qa_index': qa_index, 'video': item['video'], 'problem_type': pt,
                'gt_answer': gt, 'pred_answer': pred, 'acc': acc,
                'gt_segment': gt_seg, 'pred_segment': (s, e),
                'segment_iou': iou, 'fallback': start is None, 'output': out,
            })
        except Exception as exc:
            import traceback
            print(f'  [SKIP] idx={idx}: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue

    restore(processor, snap)
    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0.0
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    summary = {
        'config': {'grid_size': args.grid_size, 'frames': args.max_frames,
                   'audio': args.use_audio, 'resolution': args.resolution,
                   'split': args.split_name, 'dual_adapter': True,
                   'grid_adapter': os.path.basename(args.grid_adapter.rstrip('/')),
                   'answer_adapter': os.path.basename(args.answer_adapter.rstrip('/')),
                   'fallbacks': n_fallback, 'window_policy': args.window_policy},
        'mean_answer_accuracy': mean_acc,
        'mean_segment_iou': mean_iou,
        'iou_thresholds': {f'@{t}': (sum(1 for x in ious if x >= t) / len(ious) if ious else 0.0)
                           for t in (0.3, 0.5, 0.7)},
        'total_samples': n,
        'expected_samples': len(indices),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    json.dump({'summary': summary, 'details': results},
              open(args.output, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f'DUAL: n={n} acc={mean_acc:.4f} iou={mean_iou:.4f} fallback={n_fallback}')
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
