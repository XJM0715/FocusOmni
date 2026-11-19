"""
Evaluate external video models on ConcatBench (uniform sampling baseline).

Usage:
  python eval_baselines.py \
      --model_path /path/to/model \
      --data_root /path/to/ConcatBench \
      --max_frames 8 \
      --output ./results.json
"""

import os, sys, json, re, argparse
from collections import defaultdict

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_generator import get_video_duration


def load_model_and_processor(model_path):
    """Auto-detect model architecture and load correct classes."""
    from transformers import AutoModelForVision2Seq, AutoModel, AutoProcessor

    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    arch = cfg.get("architectures", ["unknown"])[0]
    print(f"  detected architecture: {arch}")

    arch_low = arch.lower()

    if "internvl" in arch_low or "intern_vl" in arch_low:
        # InternVL needs trust_remote_code and AutoModel
        model = AutoModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True, trust_remote_code=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True,
        )
        mtype = "internvl"
    elif "qwen2_5" in arch_low or "qwen2.5" in arch_low:
        model = AutoModelForVision2Seq.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        mtype = "qwen25vl"
    elif "qwen2" in arch_low:
        model = AutoModelForVision2Seq.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        mtype = "qwen2vl"
    else:
        # Fallback: try trust_remote_code
        print(f"  unknown arch, trying AutoModel with trust_remote_code=True")
        model = AutoModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True, trust_remote_code=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True,
        )
        mtype = "unknown"
    return model, processor, mtype


def extract_frames(video_path, n):
    """Uniform midpoint sampling, identical to eval_open.py / eval_api.py."""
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


def build_vl_message(frames, question, n_frames, total_duration):
    """Same prompt as eval_open.py: N frames uniformly sampled over the video."""
    timing = f"Here are {n_frames} frames from a {total_duration:.0f}s video.\n"
    content = [{"type": "image", "image": f} for f in frames]
    content.append({"type": "text", "text": timing + question})
    return [{"role": "user", "content": content}]


def run_vl_inference(model, processor, messages, max_new_tokens=512,
                     model_type="unknown"):
    """Run inference on a vision-language model."""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    # Process vision inputs (qwen_vl_utils works for Qwen-VL and most VLMs)
    try:
        from qwen_vl_utils import process_vision_info
        vis_info = process_vision_info(messages)
        image_inputs = vis_info[0] if len(vis_info) >= 1 else None
        video_inputs = vis_info[1] if len(vis_info) >= 2 else None
    except Exception:
        # Fallback: let processor handle vision from messages directly
        image_inputs, video_inputs = None, None

    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )
    try:
        inputs = inputs.to(model.device)
    except Exception:
        pass

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        )
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
    )[0]


def extract_answer(text):
    """Extract answer letter from model output. Handles various formats."""
    text = text.strip()
    # Direct single letter
    if len(text) == 1 and text.isalpha():
        return text.upper()
    # Try common patterns (ordered by specificity)
    patterns = [
        r'(?:answer\s*(?:is|:)?\s*)?\(?([A-Fa-f])\)?\.?\s*$',  # "A", "(A)", "answer: A"
        r'<answer>\s*(.*?)\s*</answer>',                          # XML tag
        r'option\s*"?([A-Fa-f])"?',
        r'choice\s*"?([A-Fa-f])"?',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            ans = m.group(1).strip()
            if len(ans) == 1 and ans.isalpha():
                return ans.upper()
    # Last resort: last single uppercase letter before punctuation/end
    m = re.findall(r'\b([A-F])\b', text)
    if m:
        return m[-1]  # take the LAST one (usually the answer comes at the end)
    return text[:1].upper() if text else ""


def extract_letter_set(text):
    """Multi-select extractor for emer_ov_mc (6 options A-F, may be multi-answer).

    Returns a normalised 'A,E' style set; falls back to single-letter logic.
    """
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
    return extract_answer(text)


def answer_acc_normalized(pred, gt, problem_type):
    """Normalized scoring (P0-2 fix): judge = yes/no keyword, case-insensitive;
    emer_ov_mc = order-insensitive multi-letter; others = exact letter match."""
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
    parser.add_argument('--data_root', type=str,
                        default='path/to/data/ConcatBench')
    parser.add_argument('--max_frames', type=int, default=8)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--resolution', type=int, default=896)
    parser.add_argument('--output', type=str, default='./baseline_results.json')
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--split_name', type=str, default='test',
                        choices=['train', 'val', 'test'])
    args = parser.parse_args()

    n_frames = args.max_frames; res = args.resolution

    # Load model
    print(f'Loading: {args.model_path}')
    model, processor, model_type = load_model_and_processor(args.model_path)
    print(f'  model_type={model_type}')

    # Set resolution
    if hasattr(processor, 'image_processor'):
        if hasattr(processor.image_processor, 'size'):
            processor.image_processor.size = {"shortest_edge": res}

    # Load ConcatBench data
    qa_path = os.path.join(args.data_root, 'qa_4tag.json')
    meta_path = os.path.join(args.data_root, 'meta.json')
    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    meta_list = []
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta_list = json.load(f)
    if args.max_samples: qa_data = qa_data[:args.max_samples]; meta_list = meta_list[:args.max_samples]
    if args.split_file:
        split = json.load(open(args.split_file, 'r', encoding='utf-8'))
        keep = set(split['splits'][args.split_name])
        has_qidx = bool(qa_data) and 'qa_index' in qa_data[0]
        qa_data = ([q for q in qa_data if q.get('qa_index', 0) in keep] if has_qidx
                   else [qa_data[i] for i in sorted(keep)])
        meta_list = [m for m in meta_list if m.get('qa_index', 0) in keep]
    print(f'Samples: {len(qa_data)}  |  f={n_frames}  |  res={res}²')

    results = []; type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

    # Helper to get GT from 4-tag solution
    def get_gt(item):
        sol = item.get("solution", "")
        m = re.search(r'<answer>\s*(\S+)\s*</answer>', sol)
        return m.group(1).strip().upper() if m else sol.strip()

    for idx, item in enumerate(tqdm(qa_data, desc=f'Baseline-{model_type}')):
        try:
            gt_answer = get_gt(item)
            problem_type = item.get('problem_type', 'free-form')
            meta = meta_list[idx] if idx < len(meta_list) else {}
            total_duration = meta.get('total_duration', None)
            video_abs = os.path.join(args.data_root, item['video'])
            data_type = item.get('data_type', 'video')

            if not os.path.exists(video_abs):
                continue

            # Every option-bearing type gets its options (not only MC/emer).
            opts = item.get('options') or []
            if opts:
                question = item['problem'] + ' Options:\n'
                for op in opts:
                    question += op + '\n'
                if problem_type == 'emer_ov_mc':
                    question += (' Please provide only the single or multiple option '
                                 'letters (e.g., A for single option or A,E for multi option).')
                else:
                    question += ' Please answer with the option letter only.'
            elif problem_type == 'judge':
                question = item['problem'] + ' Please answer Yes or No.'
            else:
                question = item['problem']

            vid_dur = total_duration if total_duration else get_video_duration(video_abs)
            frames, dur = extract_frames(video_abs, n_frames)
            if not total_duration:
                vid_dur = dur

            msg = build_vl_message(frames, question, n_frames, vid_dur)
            output = run_vl_inference(model, processor, msg, max_new_tokens=512,
                                       model_type=model_type)
            pred_answer = (extract_letter_set(output) if problem_type == 'emer_ov_mc'
                           else extract_answer(output))
            if problem_type == 'judge':
                m_yn = re.search(r'\b(yes|no)\b', output, re.IGNORECASE)
                pred_answer = m_yn.group(1).upper() if m_yn else pred_answer

            acc = answer_acc_normalized(pred_answer, gt_answer, problem_type)
            type_stats[problem_type]['correct'] += acc
            type_stats[problem_type]['total'] += 1

            results.append({
                'video': item['video'],
                'problem_type': problem_type, 'gt_answer': gt_answer,
                'pred_answer': pred_answer, 'acc': acc, 'output': output[:200],
            })
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {type(e).__name__}: {e}')
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0

    print(f'\n{"="*60}')
    print(f'BASELINE {model_type} (n={n} f={n_frames} res={res}²)')
    print(f'{"="*60}')
    print(f'Mean accuracy : {mean_acc:.4f}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.3f} ({c["correct"]}/{c["total"]})')

    model_name = os.path.basename(args.model_path.rstrip('/'))
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': {
            'model': model_name, 'model_type': model_type,
            'frames': n_frames, 'resolution': res,
            'mean_accuracy': mean_acc,
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0, 'n': c['total']}
                                 for pt, c in type_stats.items()},
            'total_samples': n,
        }, 'details': results}, f, indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
