"""
Full ConcatBench eval for Ola-7B (following Ola's official infer.py pipeline).
Video-only uniform decord sampling with dummy speech.
"""

import os, json, re, argparse
from pathlib import Path

from bench import DEFAULT_SPLIT, load_concat
from eval_open import build_question, extract_letter_set
PAD_TOKEN_ID = 151643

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
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--n_frames', type=int, default=8)
    parser.add_argument('--max_samples', type=int)
    parser.add_argument('--split_file', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--split_name', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    all_qa, _, indices = load_concat(
        args.data_root, args.split_file, args.split_name, args.max_samples)
    qa_data = [all_qa[idx] for idx in indices]

    import numpy as np
    import torch
    from decord import VideoReader, cpu
    from PIL import Image
    from collections import defaultdict
    from tqdm import tqdm

    os.environ['LOWRES_RESIZE'] = '384x32'
    os.environ['HIGHRES_BASE'] = '0x32'
    os.environ['VIDEO_RESIZE'] = f"0x{args.n_frames}"
    os.environ['VIDEO_MAXRES'] = "480"
    os.environ['VIDEO_MINRES'] = "288"
    os.environ['MAXRES'] = '1536'
    os.environ['MINRES'] = '0'
    os.environ['FORCE_NO_DOWNSAMPLE'] = '1'
    os.environ['LOAD_VISION_EARLY'] = '1'
    os.environ['PAD2STRIDE'] = '1'

    from ola.model.builder import load_pretrained_model
    from ola.conversation import conv_templates, SeparatorStyle
    from ola.datasets.preprocess import tokenizer_image_token
    from ola.mm_utils import process_anyres_video, KeywordsStoppingCriteria
    from ola.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX

    print(f"Loading Ola from {args.model_path} ...")
    tokenizer, model, image_processor, _ = load_pretrained_model(args.model_path, None)
    model = model.to('cuda').eval().bfloat16()
    conv_mode = "qwen_1_5"

    print(f'Samples: {len(qa_data)}')

    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

    for idx, item in enumerate(tqdm(qa_data, desc='Ola-7B')):
        try:
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs):
                continue

            # GT
            sol = item.get('solution', '')
            m = re.search(r'<answer>\s*(\S+)\s*</answer>', sol)
            gt = m.group(1).strip().upper() if m else sol.strip()

            # Question
            pt = item.get('problem_type', 'free-form')
            q = build_question(item)

            # ── Video (uniform frames, decord) ──
            vr = VideoReader(video_abs, ctx=cpu(0))
            nf = len(vr)
            f_idx = np.linspace(0, nf - 1, args.n_frames, dtype=int).tolist()
            frames = vr.get_batch(f_idx).asnumpy()
            video = [Image.fromarray(f) for f in frames]
            del vr

            # ── Vision processing ──
            image_processor.do_resize = False
            image_processor.do_center_crop = False
            vp_list = [process_anyres_video(f, image_processor).unsqueeze(0) for f in video]
            v_tensor = torch.cat(vp_list, dim=0).bfloat16().cuda()

            # ── Prompt ──
            qs = DEFAULT_IMAGE_TOKEN + '\n' + q
            conv = conv_templates[conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX,
                                               return_tensors="pt").unsqueeze(0).cuda()

            # Dummy speech
            ds = [torch.zeros(1, 3000, 128).bfloat16().cuda()]
            dsl = [torch.LongTensor([3000]).cuda()]
            dsw = [torch.zeros(1, 480000).cuda()]
            dsc = [torch.LongTensor([1]).cuda()]

            am = input_ids.ne(PAD_TOKEN_ID).long().cuda()
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            sc = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

            with torch.inference_mode():
                oid = model.generate(
                    inputs=input_ids, images=v_tensor, images_highres=v_tensor,
                    modalities="video",
                    speech=ds, speech_lengths=dsl, speech_chunks=dsc, speech_wav=dsw,
                    attention_mask=am, use_cache=True, stopping_criteria=[sc],
                    do_sample=False, max_new_tokens=256,
                )

            output = tokenizer.batch_decode(oid, skip_special_tokens=True)[0].strip()
            if output.endswith(stop_str):
                output = output[:-len(stop_str)].strip()

            # Extract answer (P0-2 pattern, aligned with eval_all.py)
            m2 = re.search(r'<answer>\s*(\S+)\s*</answer>', output)
            pred = m2.group(1).upper() if m2 else ''
            if not pred:
                letters = re.findall(r'\b([A-E])\b', output)
                pred = letters[-1] if letters else (output[:1].upper() if output else '?')
            if pt == 'emer_ov_mc':
                pred = extract_letter_set(m2.group(1) if m2 else output)
            elif pt == 'judge':
                m_yn = re.search(r'\b(yes|no)\b', output, re.IGNORECASE)
                pred = m_yn.group(1).upper() if m_yn else pred
            acc = answer_acc_normalized(pred, gt, pt)

            type_stats[pt]['correct'] += acc
            type_stats[pt]['total'] += 1
            results.append({'qa_index': indices[idx], 'video': item['video'], 'problem_type': pt,
                            'gt_answer': gt, 'pred_answer': pred, 'acc': acc,
                            'output': output[:200]})
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {e}')
            traceback.print_exc()
            continue

    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0
    print(f'\n{"="*60}')
    print(f'Ola-7B (n={n})  Mean Acc: {mean_acc:.4f}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.4f} ({c["correct"]}/{c["total"]})')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({'summary': {'model': 'Ola-7B', 'mean_accuracy': mean_acc,
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0, 'n': c['total']}
                                 for pt, c in type_stats.items()},
            'total_samples': n}, 'details': results}, f, indent=2, ensure_ascii=False)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
