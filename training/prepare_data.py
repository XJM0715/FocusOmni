"""
Convert qa_4tag.json into SFT training format.

[v3/v4 change] --split_file/--split_name: keep only the rows of the given
split (variant-C component split; v3/v4 default 70/15/15, run_v4_7020.sh uses
70/10/20). Training uses the train split; the test split is reserved for eval.
Row indices refer to qa_4tag.json order, and the original index is preserved
for the meta.json lookup.

Output:
  - segment_train.json : with <segment> prefix, full 4-tag loss
  - replay_train.json  : without segment prefix, full loss on context/think/answer

Usage:
  python prepare_data.py \
      --input /path/to/ConcatBench/qa_4tag.json \
      --meta /path/to/ConcatBench/meta.json \
      --split_file /path/to/split_v2_70_10_20.json --split_name train \
      --output_dir ./data \
      --replay_ratio 0.4
"""

import os
import sys
import json
import re
import argparse

TIME_PRECISION = 1  # decimal places for timestamps, matching config.SegmentOutputFormat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def extract_tag(text: str, tag: str) -> str:
    m = re.search(rf'<{tag}>\s*(.*?)\s*</{tag}>', text, re.DOTALL)
    return m.group(1).strip() if m else ""


def parse_segment_time(seg_str: str):
    """'3.5-7.2' -> (3.5, 7.2). Returns (None, None) on failure."""
    parts = seg_str.split('-')
    if len(parts) != 2:
        return None, None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True,
                        help='Path to qa_4tag.json')
    parser.add_argument('--meta', type=str, default=None,
                        help='Path to meta.json (adds total_duration for adaptive frame sampling)')
    parser.add_argument('--split_file', type=str, default=None,
                        help='split_v2_70_10_20.json; if given, keep only --split_name rows')
    parser.add_argument('--split_name', type=str, default='train',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--output_dir', type=str, default='./data')
    parser.add_argument('--replay_ratio', type=float, default=0.4,
                        help='Fraction of replay samples (rest are segment samples)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    keep_idx = None
    if args.split_file:
        with open(args.split_file, 'r', encoding='utf-8') as f:
            split = json.load(f)
        keep_idx = set(split['splits'][args.split_name])
        print(f'Split {args.split_name}: keeping {len(keep_idx)} of {len(raw)} rows')

    # Load meta.json for total_duration (used for adaptive frame sampling)
    meta_map = {}
    if args.meta and os.path.exists(args.meta):
        with open(args.meta, 'r', encoding='utf-8') as f:
            meta_list = json.load(f)
        for m in meta_list:
            meta_map[m.get("qa_index", -1)] = m
        print(f'Loaded {len(meta_map)} meta records (total_duration, segment_intervals)')

    print(f'Loaded {len(raw)} samples from {args.input}')

    segment_samples = []
    replay_samples = []
    skipped = 0

    for idx, item in enumerate(raw):
        if keep_idx is not None and idx not in keep_idx:
            continue
        solution = item['solution']

        # Parse all four tags
        seg_str = extract_tag(solution, 'segment')
        context = extract_tag(solution, 'context')
        think = extract_tag(solution, 'think')
        answer = extract_tag(solution, 'answer')

        start, end = parse_segment_time(seg_str)
        if start is None or end is None:
            skipped += 1
            continue

        # Validate basics
        if end <= start:
            skipped += 1
            continue
        if not context or not think or not answer:
            skipped += 1
            continue

        # Look up meta info (total_duration for adaptive frame sampling)
        meta = meta_map.get(idx, {})
        total_duration = meta.get('total_duration', None)

        base = {
            'video': item['video'],
            'data_type': item.get('data_type', 'video'),
            'problem': item.get('problem', ''),
            'problem_type': item.get('problem_type', ''),
            'options': item.get('options', []),
            'total_duration': total_duration,
        }

        # Build the full 4-tag solution string (matching emer_rewrite.json style)
        seg_str = f"<segment>{start:.{TIME_PRECISION}f}-{end:.{TIME_PRECISION}f}</segment>"
        full_solution = f"{seg_str}<context>{context}</context><think>{think}</think><answer>{answer}</answer>"

        segment_samples.append({
            **base,
            'solution': full_solution,
            'segment': {'start': start, 'end': end},
            'context': context,
            'think': think,
            'answer': answer,
        })

        # Replay: no segment prefix
        replay_solution = f"<context>{context}</context><think>{think}</think><answer>{answer}</answer>"
        replay_samples.append({
            **base,
            'solution': replay_solution,
            'context': context,
            'think': think,
            'answer': answer,
        })

    # Downsample replay if needed (to hit replay_ratio)
    import random
    random.seed(42)
    n_seg = len(segment_samples)
    n_replay_target = int(n_seg * args.replay_ratio / (1 - args.replay_ratio))
    if len(replay_samples) > n_replay_target:
        replay_samples = random.sample(replay_samples, n_replay_target)

    # Write as pretty-printed JSON arrays (matching emer_rewrite.json style)
    seg_path = os.path.join(args.output_dir, 'segment_train.json')
    with open(seg_path, 'w', encoding='utf-8') as f:
        json.dump(segment_samples, f, indent=2, ensure_ascii=False)

    rep_path = os.path.join(args.output_dir, 'replay_train.json')
    with open(rep_path, 'w', encoding='utf-8') as f:
        json.dump(replay_samples, f, indent=2, ensure_ascii=False)

    print(f'Segment train: {len(segment_samples)} -> {seg_path}')
    print(f'Replay train:  {len(replay_samples)} -> {rep_path}')
    print(f'Skipped: {skipped}')
    print(f'Replay ratio:  {len(replay_samples)/(len(segment_samples)+len(replay_samples)):.1%}')


if __name__ == '__main__':
    main()
