"""Evaluate the two FocusOmni adapters on the original Daily-Omni or WorldSense videos."""

import argparse
import glob
import json
import os
import re
from pathlib import Path
from collections import defaultdict

from bench import use_local_window


DEFAULT_HINT = 'Please provide your text answer within the <answer> </answer> tags.'
# Kept in sync with focusomni_experiments/shared/eval_core.py so that
# --dry_run needs neither torch nor av. Verified equal at runtime below.
TYPE_HINTS = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
    "judge": " Please answer Yes or No within the <answer> </answer> tags.",
}


def _shared():
    """Import the shared eval helpers lazily (they pull in torch / av)."""
    import eval_core
    import grid_generator
    if dict(eval_core.TYPE_HINTS) != TYPE_HINTS:
        raise RuntimeError('TYPE_HINTS drifted from shared/eval_core.py')
    return grid_generator, eval_core


# ── Dataset loaders (same normalisation as eval_generic.py) ───────────

def _build_answer(item):
    ans = item.get('answer') or item.get('Answer') or item.get('solution', '')
    ans = str(ans).strip()
    m = re.search(r'<answer>\s*(\S+)\s*</answer>', ans)
    if m:
        ans = m.group(1).strip()
    if len(ans) == 1 and ans.isalpha():
        return ans.upper()
    return ans


def _build_options(item):
    opts = (item.get('options') or item.get('candidates') or
            item.get('Choice') or item.get('choice') or [])
    if isinstance(opts, dict):
        opts = [f'{k}. {v}' for k, v in opts.items()]
    return [str(o).strip() for o in opts]


def _find_json(data_root, *candidates):
    for name in candidates:
        p = os.path.join(data_root, name)
        if os.path.exists(p):
            return p
    jsons = sorted(glob.glob(os.path.join(data_root, '*.json')))
    if jsons:
        return jsons[0]
    raise FileNotFoundError(f'No JSON found in {data_root}. Tried: {candidates}')


def load_dataset(data_root, fmt):
    """Returns records with keys: video_path, question, answer, options,
    problem_type (official category), task_type (sub-type, informational)."""
    records = []
    if fmt == 'worldsense':
        with open(_find_json(data_root, 'qa_think.json', 'qa.json'),
                  'r', encoding='utf-8') as f:
            data = json.load(f)
        video_root = os.path.join(data_root, 'videos')
        if not os.path.isdir(video_root):
            video_root = data_root
        for video_id, item in data.items():
            if not isinstance(item, dict):
                continue
            video_abs = os.path.join(video_root, f'{video_id}.mp4')
            # Official 8-category label lives at the video level (`domain`),
            # not in task.task_type. The old pipeline patched this after the
            # fact with fix_worldsense_cats.py; do it at load time instead.
            domain = item.get('domain') or 'unknown'
            i = 0
            while True:
                task = item.get(f'task{i}')
                if not task:
                    break
                records.append({
                    'video_path': video_abs,
                    'question': task.get('question', ''),
                    'answer': _build_answer(task),
                    'options': _build_options(task),
                    'problem_type': domain,
                    'task_type': task.get('task_type', ''),
                })
                i += 1

    elif fmt == 'dailyomni':
        with open(_find_json(data_root, 'qa_think.json', 'qa.json'),
                  'r', encoding='utf-8') as f:
            data = json.load(f)
        video_root = os.path.join(data_root, 'videos')
        if not os.path.isdir(video_root):
            video_root = data_root
        for item in data:
            if not isinstance(item, dict):
                continue
            video_id = item.get('video_id', '')
            video_abs = os.path.join(video_root, video_id,
                                     f'{video_id}_video.mp4')
            records.append({
                'video_path': video_abs,
                'question': item.get('Question', ''),
                'answer': _build_answer(item),
                'options': _build_options(item),
                'problem_type': item.get('Type', 'video'),
                'task_type': item.get('Type', ''),
            })

    else:
        raise ValueError(f'Unknown data_format: {fmt}')
    return records


def build_question(record):
    """Byte-identical to eval_generic.py so results stay comparable."""
    q_text = record['question']
    if record['options']:
        q_text += ' Options:\n' + '\n'.join(record['options'])
    hint = TYPE_HINTS.get(record['problem_type'], DEFAULT_HINT)
    return q_text + ' ' + hint


# ── Model loading ─────────────────────────────────────────────────────

def _trim_grid_cache(cache_dir, keep):
    """Bound the on-disk grid cache: delete the oldest images beyond `keep`.

    Transfer evaluation visits every video once (dailyomni/worldsense are
    grouped by video), so a large persistent cache only wastes disk. Keeping
    a small window still lets consecutive questions on the same video reuse
    their grid. keep <= 0 disables the bound.
    """
    if keep <= 0:
        return
    try:
        names = [n for n in os.listdir(cache_dir) if n.endswith('.jpg')]
    except OSError:
        return
    if len(names) <= keep:
        return
    paths = []
    for n in names:
        p = os.path.join(cache_dir, n)
        try:
            paths.append((os.path.getmtime(p), p))
        except OSError:
            continue
    paths.sort()
    for _, p in paths[:len(paths) - keep]:
        try:
            os.unlink(p)
        except OSError:
            pass


def load_dual(base_model, grid_adapter, answer_adapter, processor_path, device):
    import torch
    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    from peft import PeftModel
    print(f'Loading base: {base_model}', flush=True)
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, local_files_only=True)
    print(f'Loading answer adapter: {answer_adapter}', flush=True)
    model = PeftModel.from_pretrained(base, answer_adapter, adapter_name='answer')
    print(f'Loading grid adapter: {grid_adapter}', flush=True)
    model.load_adapter(grid_adapter, adapter_name='grid', is_trainable=False)
    model = model.to(device).eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(
        processor_path or base_model, use_fast=False, local_files_only=True)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def apply_eval_settings(processor, res):
    if hasattr(processor, 'video_processor'):
        processor.video_processor.max_pixels = res * res
        processor.video_processor.size = {'shortest_edge': res}
    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = 2 * 1024 * 1024
        processor.image_processor.size = {'shortest_edge': 448}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_format', required=True,
                   choices=['worldsense', 'dailyomni'])
    p.add_argument('--data_root', required=True)
    p.add_argument('--base_model', default=None)
    p.add_argument('--grid_adapter', default=None)
    p.add_argument('--answer_adapter', default=None)
    p.add_argument('--processor_path', default=None)
    p.add_argument('--grid_size', type=int, default=3)
    p.add_argument('--cell_size', type=int, default=340)
    p.add_argument('--max_frames', type=int, default=8)
    p.add_argument('--resolution', type=int, default=448)
    p.add_argument('--use_audio', action='store_true', default=True)
    p.add_argument('--no_audio', dest='use_audio', action='store_false')
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--grid_cache', default=None)
    p.add_argument('--grid_cache_max', type=int, default=128,
                   help='keep at most this many cached grid images '
                        '(0 = unlimited); oldest are deleted first')
    p.add_argument('--window_policy', choices=('strict', 'recorded'), default='recorded',
                   help='use the archived acceptance rule by default')
    p.add_argument('--output', default=None)
    p.add_argument('--dry_run', action='store_true',
                   help='only parse the dataset and print counts, no model')
    args = p.parse_args()
    if args.grid_cache is None:
        args.grid_cache = os.path.join('grid_cache', args.data_format)

    records = load_dataset(args.data_root, args.data_format)
    if args.max_samples:
        records = records[:args.max_samples]

    by_type = defaultdict(int)
    for r in records:
        by_type[r['problem_type']] += 1
    print(f'[{args.data_format}] records={len(records)} '
          f'categories={len(by_type)}', flush=True)
    for pt, n in sorted(by_type.items()):
        print(f'  {pt:22s}: {n}', flush=True)

    if args.dry_run:
        missing = sum(1 for r in records
                      if not os.path.exists(r['video_path']))
        print(f'  missing video files: {missing}/{len(records)}')
        for r in records[:2]:
            print(f'  sample: {os.path.basename(r["video_path"])} -> '
                  f'{build_question(r)[:200]!r}', flush=True)
        return

    import torch
    if not (args.base_model and args.grid_adapter and args.answer_adapter):
        raise SystemExit('--base_model / --grid_adapter / --answer_adapter '
                         'are required unless --dry_run')
    gg, ec = _shared()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, processor = load_dual(args.base_model, args.grid_adapter,
                                 args.answer_adapter, args.processor_path,
                                 device)
    apply_eval_settings(processor, args.resolution)
    os.makedirs(args.grid_cache, exist_ok=True)

    K = args.grid_size
    n_dense = args.max_frames
    print(f'[{args.data_format}] grid={K}x{K} frames={n_dense} '
          f'res={args.resolution} audio={args.use_audio}', flush=True)

    results = []
    type_stats = defaultdict(lambda: {'correct': 0.0, 'total': 0})
    n_fallback = 0
    n_missing = 0
    n_grid_new = 0
    n_grid_reused = 0
    dur_cache = {}

    from tqdm import tqdm
    for idx, rec in enumerate(tqdm(records, desc=args.data_format)):
        try:
            video_abs = rec['video_path']
            if not os.path.exists(video_abs):
                n_missing += 1
                continue
            question = build_question(rec)
            if video_abs not in dur_cache:
                dur_cache[video_abs] = gg.get_video_duration(video_abs)
            dur = dur_cache[video_abs]

            stem = os.path.splitext(os.path.basename(video_abs))[0]
            grid_path = os.path.join(
                args.grid_cache, f'{stem}_grid{K}x{K}.jpg')
            if not os.path.exists(grid_path):
                gg.generate_grid(video_abs, K=K, cell_size=args.cell_size,
                                 output_dir=args.grid_cache)
                n_grid_new += 1
                _trim_grid_cache(args.grid_cache, args.grid_cache_max)
            else:
                n_grid_reused += 1
            cells = ec._rebuild_cells(dur, K)

            # ── Stage 1: grid adapter ──
            model.set_adapter('grid')
            s1_output = ec.run_grid_stage1(model, processor, device, grid_path,
                                           gg.build_time_mapping(cells), question)
            pred_s, pred_e = ec.extract_segment(s1_output)

            # ── Stage 2: answer adapter ──
            model.set_adapter('answer')
            if use_local_window(pred_s, pred_e, dur, args.window_policy):
                seg_dur = pred_e - pred_s
                s2_fps = n_dense / seg_dur if seg_dur > 0 else 1.0
                s2_prefix = (f'Here is a video ({dur:.1f}s total). '
                             f'{n_dense}f from segment '
                             f'({pred_s:.1f}s-{pred_e:.1f}s).\n')
                s2_start, s2_end = pred_s, pred_e
            else:
                n_fallback += 1
                s2_fps = n_dense / dur if dur > 0 else 0.5
                s2_prefix = (f'Here is a video ({dur:.1f}s total). '
                             f'{n_dense}f adaptively.\n')
                s2_start, s2_end = None, None

            s2_output = ec.run_dense_stage2(
                model, processor, device, video_abs,
                s2_prefix + question, 'video', n_dense, s2_fps,
                max_new_tokens=512, sample_start=s2_start, sample_end=s2_end,
                use_audio=args.use_audio)

            pred_answer = ec.extract_tag(s2_output, 'answer') or s2_output
            acc = ec.answer_acc(pred_answer, rec['answer'], rec['problem_type'])
            type_stats[rec['problem_type']]['correct'] += acc
            type_stats[rec['problem_type']]['total'] += 1
            results.append({
                'video': os.path.basename(video_abs),
                'problem_type': rec['problem_type'],
                'task_type': rec['task_type'],
                'gt_answer': rec['answer'],
                'pred_answer': pred_answer,
                'acc': acc,
                'pred_segment': [pred_s, pred_e],
                'fallback': s2_start is None,
                'output': s2_output[:1000],
            })
        except Exception as exc:
            import traceback
            print(f'  [SKIP] idx={idx}: {type(exc).__name__}: {exc}',
                  flush=True)
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = (sum(r['acc'] for r in results) / n) if n else 0.0
    summary = {
        'config': {'grid_size': K, 'frames': n_dense,
                   'resolution': args.resolution,
                   'format': args.data_format,
                   'audio': args.use_audio, 'dual_adapter': True,
                   'grid_adapter': os.path.basename(
                       (args.grid_adapter or '').rstrip('/')),
                   'answer_adapter': os.path.basename(
                       (args.answer_adapter or '').rstrip('/')),
                   'fallbacks': n_fallback, 'window_policy': args.window_policy,
                   'missing_videos': n_missing,
                   'grid_cache_max': args.grid_cache_max,
                   'grids_generated': n_grid_new,
                   'grids_reused': n_grid_reused},
        'mean_accuracy': mean_acc,
        'per_problem_type': {
            pt: {'acc': c['correct'] / c['total'] if c['total'] else 0.0,
                 'n': c['total']}
            for pt, c in sorted(type_stats.items())},
        'total_samples': n,
    }

    print(f'\n{"=" * 60}')
    print(f'DUAL {args.data_format.upper()} '
          f'(n={n} grid={K}x{K} f={n_dense} res={args.resolution})')
    print(f'{"=" * 60}')
    print(f'Mean accuracy : {mean_acc:.4f}')
    print(f'Grids         : {n_grid_new} generated, {n_grid_reused} reused, '
          f'cache_max={args.grid_cache_max}')
    print(f'Fallbacks     : {n_fallback}/{n} | missing videos: {n_missing}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0.0
        print(f'  {pt:22s}: {a:.4f} ({c["correct"]:.0f}/{c["total"]})')

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'details': results}, f,
                      indent=2, ensure_ascii=False)
        print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
