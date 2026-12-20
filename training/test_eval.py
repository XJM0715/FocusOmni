"""[retrain_v3/v4] Test-split eval — concat-style two-stage full-modality pipeline.

Mirrors focusomni_experiments/concat/eval_concat.py (the original FocusOmni eval):
  Stage 1: K×K grid image + labeled time map -> <segment>start-end</segment>
  Stage 2: adaptive dense frames inside the predicted segment + segment-cropped
           audio -> full four-tag output.

Differences from eval_concat.py:
  1. --split_file/--split_name: evaluates only the selected rows of the
     variant-C 70/15/15 split (train is used for SFT, test here). Row indices
     are qa_4tag.json order; meta.json is indexed by the original row index.
  2. run_test_eval(...) is importable so train_lora_sft.py can evaluate the
     in-memory adapter every N steps without reloading the model.

Standalone usage (re-eval any saved LoRA checkpoint, no training needed):
  python test_eval.py \
      --model_path  /…/pretrained/humanomniv2 \
      --lora_path   ./output/lora_segment_v4/checkpoint-1500 \
      --data_root   /…/data/ConcatBench \
      --split_file  /…/retrain_v2/split_v1_70_15_15.json --split_name test \
      --grid_size 3 --max_frames 8 --resolution 896 --use_audio \
      --output ./test_eval_step1500.json
"""

import os
import sys
import json
import argparse
from collections import defaultdict

import torch
from tqdm import tqdm


def _shared_dir():
    d = os.environ.get('FO_SHARED')
    if d and os.path.isdir(d):
        return d
    # sibling layout: <script dir>/../focusomni_experiments/shared
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'eval')


sys.path.insert(0, _shared_dir())
from grid_generator import generate_grid, build_time_mapping, get_video_duration
from eval_core import (
    extract_tag, extract_segment, answer_acc, seg_iou, _rebuild_cells,
    TYPE_HINTS, run_grid_stage1, run_dense_stage2,
)


def _snapshot_processor(processor):
    snap = {}
    vp = getattr(processor, 'video_processor', None)
    if vp is not None:
        snap['video'] = (vp.max_pixels, dict(vp.size) if isinstance(vp.size, dict) else vp.size)
    ip = getattr(processor, 'image_processor', None)
    if ip is not None:
        snap['image'] = (ip.max_pixels, dict(ip.size) if isinstance(ip.size, dict) else ip.size)
    return snap


def _apply_eval_settings(processor, res):
    """Same processor settings as eval_concat.py: video at res², image at 2M px
    (needed so the 3×3 grid image is not crushed by the training-time 224px cap)."""
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = res * res
        processor.video_processor.size = {"shortest_edge": res}
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {"shortest_edge": 448}


def _restore_processor(processor, snap):
    vp = getattr(processor, 'video_processor', None)
    if vp is not None and 'video' in snap:
        vp.max_pixels, vp.size = snap['video']
    ip = getattr(processor, 'image_processor', None)
    if ip is not None and 'image' in snap:
        ip.max_pixels, ip.size = snap['image']


def run_test_eval(model, processor, device,
                  data_root, split_file, split_name='test',
                  out_path=None, grid_size=3, max_frames=8, resolution=896,
                  use_audio=True, max_samples=None, grid_cache=None,
                  log=print):
    """Evaluate `model` on the selected split. Returns the summary dict.

    `model` may be a plain Qwen2_5OmniThinker... or a PeftModel — the adapter
    active at call time is what gets evaluated.
    """
    qa_path = os.path.join(data_root, 'qa_4tag.json')
    meta_path = os.path.join(data_root, 'meta.json')
    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    meta_list = []
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta_list = json.load(f)

    if split_file:
        with open(split_file, 'r', encoding='utf-8') as f:
            split = json.load(f)
        indices = sorted(split['splits'][split_name])
    else:
        indices = list(range(len(qa_data)))
    if max_samples:
        indices = indices[:max_samples]

    K = grid_size
    n_dense = max_frames
    log(f'[test-eval] split={split_name} n={len(indices)} | grid={K}x{K} | '
        f'stage2={n_dense}f | audio={use_audio} | res={resolution}²')

    if grid_cache is None:
        grid_cache = out_path + '.grid_cache' if out_path else './grid_cache_test'
    os.makedirs(grid_cache, exist_ok=True)

    snap = _snapshot_processor(processor)
    _apply_eval_settings(processor, resolution)
    was_training = model.training
    model.eval()

    # Training disables KV cache (gradient checkpointing forces use_cache=False);
    # without this, generation would recompute the whole prefix every step.
    cfg = getattr(model, 'config', None)
    old_use_cache = getattr(cfg, 'use_cache', None) if cfg is not None else None
    if cfg is not None:
        cfg.use_cache = True

    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    all_ious = []
    fallback_count = 0

    try:
        for idx in tqdm(indices, desc=f'test-eval[{split_name}]', disable=None):
            try:
                item = qa_data[idx]
                gt_answer = extract_tag(item['solution'], 'answer')
                problem_type = item.get('problem_type', 'free-form')
                meta = meta_list[idx] if idx < len(meta_list) else {}
                gt_seg = meta.get('asked_segment_interval')
                total_duration = meta.get('total_duration', None)
                video_abs = os.path.join(data_root, item['video'])
                data_type = item.get('data_type', 'video')

                if problem_type in ('multiple choice', 'emer_ov_mc'):
                    question = item['problem'] + ' Options:\n'
                    for op in item.get('options', []):
                        question += op + '\n'
                else:
                    question = item['problem']
                full_question = question + TYPE_HINTS.get(
                    problem_type,
                    ' Please provide your text answer within the <answer> </answer> tags.')

                vid_dur = total_duration if total_duration else get_video_duration(video_abs)

                # ── Stage 1: grid visual search ──
                vid_basename = os.path.splitext(os.path.basename(item['video']))[0]
                grid_path = os.path.join(grid_cache, f'{vid_basename}_grid{K}x{K}.jpg')
                if not os.path.exists(grid_path):
                    generate_grid(video_abs, K=K, cell_size=340, output_dir=grid_cache)
                cells = _rebuild_cells(vid_dur, K)
                s1_output = run_grid_stage1(model, processor, device, grid_path,
                                            build_time_mapping(cells), full_question)
                pred_s, pred_e = extract_segment(s1_output)

                # ── Stage 2: adaptive dense frames + segment-cropped audio ──
                if pred_s is not None and pred_e is not None and pred_e > pred_s and n_dense > 0:
                    stage2_fallback = False
                    seg_dur = pred_e - pred_s
                    s2_fps = n_dense / seg_dur if seg_dur > 0 else 1.0
                    s2_timing = (
                        f'Here is a {data_type} ({vid_dur:.1f}s total). '
                        f'{n_dense} frames are sampled from the identified '
                        f'relevant segment ({pred_s:.1f}s-{pred_e:.1f}s).\n')
                    s2_nf, s2_start, s2_end = n_dense, pred_s, pred_e
                else:
                    stage2_fallback = True
                    fallback_count += 1
                    s2_fps = n_dense / vid_dur if vid_dur > 0 else 0.5
                    s2_nf, s2_start, s2_end = n_dense, None, None
                    s2_timing = (
                        f'Here is a {data_type} ({vid_dur:.1f}s total). '
                        f'{n_dense} frames at {s2_fps} fps.\n')

                s2_output = run_dense_stage2(
                    model, processor, device, video_abs,
                    s2_timing + full_question, data_type,
                    s2_nf, s2_fps, max_new_tokens=1024,
                    sample_start=s2_start, sample_end=s2_end,
                    use_audio=use_audio)
                pred_answer = extract_tag(s2_output, 'answer') or s2_output
                if pred_s is None:
                    pred_s, pred_e = extract_segment(s2_output)

                acc = answer_acc(pred_answer, gt_answer, problem_type)
                iou = (seg_iou(pred_s, pred_e, gt_seg[0], gt_seg[1])
                       if gt_seg and pred_s is not None else 0.0)
                all_ious.append(iou)
                type_stats[problem_type]['correct'] += acc
                type_stats[problem_type]['total'] += 1

                results.append({
                    'qa_index': idx,
                    'video': item['video'], 'problem': item['problem'][:120],
                    'problem_type': problem_type, 'gt_answer': gt_answer,
                    'pred_answer': pred_answer, 'gt_segment': gt_seg,
                    'pred_segment': (pred_s, pred_e) if pred_s else None,
                    'answer_acc': acc, 'segment_iou': iou,
                    'stage2_fallback': stage2_fallback, 'output': s2_output,
                })
            except Exception as e:
                import traceback
                log(f'  [SKIP] idx={idx}: {type(e).__name__}: {e}')
                traceback.print_exc()
                continue
    finally:
        model.train(was_training)
        _restore_processor(processor, snap)
        if cfg is not None and old_use_cache is not None:
            cfg.use_cache = old_use_cache

    n = len(results)
    mean_acc = sum(r['answer_acc'] for r in results) / n if n else 0.0
    mean_iou = sum(all_ious) / len(all_ious) if all_ious else 0.0

    log(f'{"=" * 60}')
    log(f'TEST-EVAL ({split_name}, n={n}, grid={K}x{K}, f={n_dense}, audio={use_audio})')
    log(f'  Answer accuracy : {mean_acc:.4f}')
    log(f'  Segment IoU     : {mean_iou:.4f}')
    for th in (0.3, 0.5, 0.7):
        if all_ious:
            log(f'  IoU@{th}          : {sum(1 for x in all_ious if x >= th) / len(all_ious):.4f}')
    log(f'  Fallbacks       : {fallback_count}/{n}')

    summary = {
        'config': {'grid_size': K, 'frames': n_dense, 'audio': use_audio,
                   'resolution': resolution, 'split': split_name,
                   'fallbacks': fallback_count},
        'mean_answer_accuracy': mean_acc,
        'mean_segment_iou': mean_iou,
        'iou_thresholds': {f'@{t}': (sum(1 for x in all_ious if x >= t) / len(all_ious)
                                     if all_ious else 0.0) for t in (0.3, 0.5, 0.7)},
        'per_problem_type': {pt: {'acc': c['correct'] / c['total'] if c['total'] else 0.0,
                                  'n': c['total']} for pt, c in sorted(type_stats.items())},
        'total_samples': n,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'details': results}, f, indent=2, ensure_ascii=False)
        log(f'  saved -> {out_path}')
    return summary


# ═══════════════════════════════════════════════════════════════════════
# Standalone CLI: evaluate a base (+ optional LoRA adapter) checkpoint
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--lora_path', type=str, default=None,
                        help='LoRA adapter dir (checkpoint-*/best/final); omit for base model')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--split_name', type=str, default='test')
    parser.add_argument('--grid_size', type=int, default=3)
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--resolution', type=int, default=896)
    parser.add_argument('--use_audio', action='store_true')
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--grid_cache', type=str, default=None)
    parser.add_argument('--output', type=str, default='./test_eval.json')
    args = parser.parse_args()

    from transformers import (Qwen2_5OmniThinkerForConditionalGeneration,
                              Qwen2_5OmniProcessor)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading base: {args.model_path}')
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    if args.lora_path:
        from peft import PeftModel
        print(f'Loading LoRA: {args.lora_path}')
        model = PeftModel.from_pretrained(model, args.lora_path)
        model = model.merge_and_unload()
    model = model.to(device)

    processor = Qwen2_5OmniProcessor.from_pretrained(
        args.model_path, use_fast=False, local_files_only=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    run_test_eval(model, processor, device,
                  data_root=args.data_root, split_file=args.split_file,
                  split_name=args.split_name, out_path=args.output,
                  grid_size=args.grid_size, max_frames=args.max_frames,
                  resolution=args.resolution, use_audio=args.use_audio,
                  max_samples=args.max_samples, grid_cache=args.grid_cache)


if __name__ == '__main__':
    main()
