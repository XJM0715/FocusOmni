"""
Shared inference + metrics for all FocusOmni experiments.
Import this from every eval script — no code duplication.
"""

import re, os, subprocess, tempfile
from typing import Optional, Tuple

# ── System prompts ───────────────────────────────────────────────────

SYSTEM_PROMPT_S1 = """You are a helpful assistant. Your primary goal is to deeply analyze and interpret information from available various modalities (image, video, audio, text context) to answer questions with human-like depth and a clear, traceable thought process.

The video may contain multiple concatenated segments, only part of which is relevant to the question. First identify the most relevant time segment of the video for answering the question, and output it within the <segment> </segment> tags (format: start_time-end_time in seconds, e.g. <segment>10.5-50.1</segment>).

Begin by thoroughly understanding the image, video, audio or other available context information, and then proceed with an in-depth analysis related to the question.

In reasoning, It is encouraged to incorporate self-reflection and verification into your reasoning process. You are encouraged to review the image, video, audio, or other context information to ensure the answer accuracy.

Provide your understanding of the image, video, and audio between the <context> </context> tags, detail the reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.
"""

SYSTEM_PROMPT_S2 = SYSTEM_PROMPT_S1

# Stage 2 with audio: audio+video dual inference. Keep <segment> instruction
# but emphasise temporal grounding first, before the answer.
SYSTEM_PROMPT_S2_AUDIO = """You are a helpful assistant. Your primary goal is to deeply analyze and interpret information from available various modalities (image, video, audio, text context) to answer questions with human-like depth and a clear, traceable thought process.

The video may contain multiple concatenated segments, only part of which is relevant to the question. Crucially, you must first identify the most relevant time segment of the video for answering the question, and output it within the <segment> </segment> tags (format: start_time-end_time in seconds, e.g. <segment>10.5-50.1</segment>).

Begin by thoroughly understanding the image, video, audio or other available context information, and then proceed with an in-depth analysis related to the question.

In reasoning, It is encouraged to incorporate self-reflection and verification into your reasoning process. You are encouraged to review the image, video, audio, or other context information to ensure the answer accuracy.

Provide your understanding of the image, video, and audio between the <context> </context> tags, detail the reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags.
"""


# ── Parsing ──────────────────────────────────────────────────────────

def extract_tag(text, tag):
    m = re.search(rf'<{tag}>\s*(.*?)\s*</{tag}>', text, re.DOTALL)
    return m.group(1).strip() if m else ""


def extract_segment(text) -> Tuple[Optional[float], Optional[float]]:
    m = re.search(r'<segment>\s*([\d.]+)\s*-\s*([\d.]+)\s*</segment>', text)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def answer_acc(pred, gt, problem_type):
    """[P0-2 fix] judge: yes/no keyword match (case/punctuation-insensitive);
    emer_ov_mc: order-insensitive multi-letter; others: exact (case-insensitive
    for letters)."""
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
        def _norm_multi(s):
            return ','.join(sorted(x.strip().upper() for x in s.replace(' ', '').split(',') if x.strip()))
        return 1.0 if _norm_multi(pred) == _norm_multi(gt) else 0.0
    if problem_type in ("multiple choice", "emer_ov_mc"):
        return 1.0 if pred.upper() == gt.upper() else 0.0
    return 1.0 if pred.lower() == gt.lower() else 0.0


def seg_iou(ps, pe, gs, ge):
    if ps is None or gs is None:
        return 0.0
    inter = max(0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 0 else 0.0


def _rebuild_cells(duration, K, offset=0.0):
    N = K * K; seg_dur = duration / N
    return [{"index": i, "row": i // K, "col": i % K,
             "start": round(offset + i * seg_dur, 1),
             "end": round(offset + (i + 1) * seg_dur, 1)} for i in range(N)]


def extract_audio_segment(video_path, start, end):
    """Extract audio from [start, end] of a video to a temp WAV file."""
    dur = end - start
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-ss", str(start), "-t", str(dur),
        "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000",
        "-ac", "1", tmp.name,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        os.unlink(tmp.name)
        raise
    return tmp.name


def check_video_has_audio(video_path):
    """Check if a video file contains an audio track."""
    try:
        import av
        with av.open(video_path) as container:
            return any(stream.type == "audio" for stream in container.streams)
    except Exception:
        return False


def get_video_info(video_path):
    """Return (total_duration, total_frames) for a video file."""
    dur, frames = 60.0, 100
    try:
        import av
        container = av.open(video_path)
        vs = next((s for s in container.streams if s.type == 'video'), None)
        if vs:
            if vs.duration:
                dur = float(vs.duration * vs.time_base)
            frames = vs.frames or 100
        container.close()
    except Exception:
        pass
    return dur, frames


# ── Type hints ───────────────────────────────────────────────────────

TYPE_HINTS = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
    "judge": " Please answer Yes or No within the <answer> </answer> tags.",
}


# ── Inference helpers ────────────────────────────────────────────────

def _run_inference(model, processor, device, msg, max_new_tokens, use_audio=False):
    import torch
    from qwen_omni_utils import process_mm_info

    """Shared inference — single forward pass.
    Note: use_audio_in_video is always False because we handle audio as a
    separate content block (not embedded in video). Setting it True causes
    RoPE position mismatch in Qwen2.5-Omni."""
    audios, images, videos = process_mm_info(msg, use_audio_in_video=False)
    text = processor.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)
    audio_kw = {"audio": audios} if audios else {}
    inputs = processor(text=text, images=images, videos=videos,
                       return_tensors='pt', padding=True, use_audio_in_video=False,
                       **audio_kw)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id)
    return processor.decode(out_ids[0][inputs['input_ids'].shape[1]:],
                            skip_special_tokens=True, clean_up_tokenization_spaces=False)


def run_grid_stage1(model, processor, device, grid_path, time_map, question,
                    max_new_tokens=512):
    """Stage 1 (Grid): K×K grid image → predict <segment>."""
    user_text = (
        f"Here is a grid overview showing the entire video timeline.\n"
        f"Each cell contains one representative frame from its time interval.\n"
        f"The time range is labeled above each cell.\n\n"
        f"{time_map}\n\n{question}"
    )
    msg = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_S1}]},
        {"role": "user", "content": [
            {"type": "image", "image": grid_path},
            {"type": "text", "text": user_text},
        ]},
    ]
    return _run_inference(model, processor, device, msg, max_new_tokens, use_audio=False)


def run_video_stage1(model, processor, device, video_path, question, data_type,
                     n_frames, fps, max_new_tokens=256, use_audio=False):
    """Stage 1 (Video baseline): sparse video frames → predict <segment>."""
    video_content = {
        "type": data_type, data_type: video_path,
        "max_frames": n_frames, "fps": fps,
    }
    user_content = [video_content]

    if use_audio and check_video_has_audio(video_path):
        user_content.append({"type": "audio", "audio": video_path})
        prefix = f"Here is a {data_type}, with the audio from the video.\n"
    else:
        prefix = ""

    user_content.append({"type": "text", "text": prefix + question})
    msg = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_S1}]},
        {"role": "user", "content": user_content},
    ]
    return _run_inference(model, processor, device, msg, max_new_tokens, use_audio=use_audio)


def run_dense_stage2(model, processor, device, video_path, question,
                     data_type, n_frames, fps, max_new_tokens,
                     sample_start=None, sample_end=None, use_audio=False):
    """Stage 2: dense video sampling within predicted segment.
    When audio is enabled and a segment is specified, the audio track is
    truncated to match the segment window, keeping video/audio temporally aligned."""
    video_content = {
        "type": data_type, data_type: video_path,
        "max_frames": n_frames, "fps": fps,
    }
    if sample_start is not None and sample_end is not None:
        # [P1-10 fix] qwen_omni_utils (deployed 0.0.9) reads the window from
        # video_start/video_end (torchvision/decord/torchcodec all support it).
        # sample_start/sample_end were unknown keys and were SILENTLY IGNORED:
        # S2 always saw uniform full-video frames, so the predicted segment
        # never reached the video input (only the audio crop + timing text).
        video_content["video_start"] = sample_start
        video_content["video_end"] = sample_end

    user_content = [video_content]

    audio_tmp = None
    has_audio = use_audio and check_video_has_audio(video_path)
    if has_audio:
        if sample_start is not None and sample_end is not None:
            audio_tmp = extract_audio_segment(video_path, sample_start, sample_end)
            user_content.append({"type": "audio", "audio": audio_tmp})
        else:
            user_content.append({"type": "audio", "audio": video_path})
        prefix = f"Here is a {data_type}, with the audio from the video.\n"
    else:
        prefix = ""

    user_text = prefix + question
    if has_audio:
        user_text += ('\n\nWhen answering, first locate the relevant time segment '
                      'within <segment>start-end</segment> tags (e.g. <segment>10.5-50.1</segment>), '
                      'then provide your final answer within <answer> </answer> tags.')
    user_content.append({"type": "text", "text": user_text})

    sys_prompt = SYSTEM_PROMPT_S2_AUDIO if has_audio else SYSTEM_PROMPT_S2
    msg = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": user_content},
    ]
    try:
        return _run_inference(model, processor, device, msg, max_new_tokens, use_audio=False)
    finally:
        if audio_tmp:
            try:
                os.unlink(audio_tmp)
            except FileNotFoundError:
                pass
