

import os
import json
import re
import torch
import argparse
from tqdm import tqdm
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, AutoProcessor
from qwen_omni_utils import process_mm_info


SYSTEM_PROMPT = """You are a helpful assistant. Your primary goal is to deeply analyze and interpret information from available various modalities (image, video, audio, text context) to answer questions with human-like depth and a clear, traceable thought process.

Begin by thoroughly understanding the image, video, audio or other available context information, and then proceed with an in-depth analysis related to the question.

In reasoning, It is encouraged to incorporate self-reflection and verification into your reasoning process. You are encouraged to review the image, video, audio, or other context information to ensure the answer accuracy.

Provide your understanding of the image, video, and audio between the <context> </context> tags, detail the reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.
"""

MAX_FRAMES = 32
FPS = 1.0

TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
    "judge": " Please answer Yes or No within the <answer> </answer> tags.",
}


def extract_context(text):
    """Extract <context>...</context>"""
    match = re.search(r'<context>\s*(.*?)\s*</context>', text, re.DOTALL)
    return match.group(0) if match else "<context></context>"


def extract_think(text):
    """Extract <think>...</think>"""
    match = re.search(r'<think>\s*(.*?)\s*</think>', text, re.DOTALL)
    return match.group(0) if match else "<think></think>"


def extract_answer(text):
    """Extract text between <answer>...</answer>, returns only the inner text"""
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_answer_tag(text):
    """Extract <answer>...</answer>"""
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    return match.group(0) if match else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to the stage-1 SFT checkpoint')
    parser.add_argument('--concat-dir', type=str, required=True,
                        help='Concat output directory (contains qa.json + meta.json + videos/)')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit the number of processed samples')
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).cuda()
    model.eval()

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if not hasattr(processor, "tokenizer"):
        processor.tokenizer = processor
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    qa_path = os.path.join(args.concat_dir, "qa.json")
    meta_path = os.path.join(args.concat_dir, "meta.json")
    with open(qa_path, "r") as f:
        qa_data = json.load(f)
    with open(meta_path, "r") as f:
        meta_data = json.load(f)

    if args.max_samples:
        qa_data = qa_data[:args.max_samples]
        meta_data = meta_data[:args.max_samples]

    output_records = []

    for idx, (qa, meta) in enumerate(tqdm(zip(qa_data, meta_data), total=len(qa_data),
                                           desc="Generating 3-tag outputs")):
        segment = meta.get("asked_segment_interval")
        if segment is None:
            continue

        video_path = os.path.join(args.concat_dir, qa["video"])

        gt_answer_text = extract_answer(qa["solution"])

        problem_type = qa.get("problem_type", "video")
        if qa.get("options"):
            question = qa["problem"] + "\nOptions:\n"
            for op in qa["options"]:
                question += op + "\n"
        else:
            question = qa["problem"]

        text_prompt = (
            f"The video contains the content relevant to answering the question "
            f"roughly between {segment[0]:.1f}s and {segment[1]:.1f}s. "
            f"Focus on that time range.\n\n"
            f"Question: {question}\n\n"
            f"The correct answer is: {gt_answer_text}\n\n"
            f"Now, based on the video and knowing the above is the correct answer, "
            f"describe the relevant visual/audio observations in <context> tags, "
            f"then provide step-by-step reasoning in <think> tags "
            f"that leads to this answer."
        )

        message = [{
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}]
        }, {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path, "max_frames": MAX_FRAMES, "fps": FPS},
                {"type": "text", "text": f"Here is a video.\n{text_prompt}"}
            ]
        }]

        audios, images, videos = process_mm_info(message, use_audio_in_video=False)

        video_token = getattr(processor, 'video_token', '<|video_pad|>')
        chat_text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{video_token}{text_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        model_inputs = processor(
            text=[chat_text], videos=videos,
            return_tensors="pt", padding=True, use_audio_in_video=False
        )
        model_inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                        for k, v in model_inputs.items()}

        with torch.inference_mode():
            output_ids = model.generate(
                **model_inputs,
                use_audio_in_video=False,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=processor.tokenizer.eos_token_id,
                pad_token_id=processor.tokenizer.pad_token_id,
            )

        output_text = processor.decode(
            output_ids[0][model_inputs["input_ids"][0].size(0):],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        context_part = extract_context(output_text)
        think_part = extract_think(output_text)

        sol_4tag = f"<segment>{segment[0]}-{segment[1]}</segment>{context_part}{think_part}<answer>{gt_answer_text}</answer>"

        output_records.append({
            "video": qa["video"],
            "data_type": qa.get("data_type", "video"),
            "problem": qa["problem"],
            "problem_type": problem_type,
            "solution": sol_4tag,
            "answer": gt_answer_text,
            "options": qa.get("options", []),
        })

        if not context_part or not think_part:
            tqdm.write(f"[WARN] idx={idx}: incomplete output. "
                       f"context={bool(context_part)}, think={bool(think_part)}")

    output_path = os.path.join(args.output_dir, "qa_4tag.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_records, f, indent=2, ensure_ascii=False)
    print(f"\nDone. {len(output_records)} records saved to {output_path}")
    print(f"Copy videos/ from {args.concat_dir} to {args.output_dir}/videos/ before training.")


if __name__ == "__main__":
    main()
