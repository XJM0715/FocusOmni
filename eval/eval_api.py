"""
API-based ConcatBench evaluation for proprietary models.

Each video is represented by N frames sampled uniformly over its full
duration and sent as images together with the question text. The same
prompt and scoring are used as in eval_open.py, so proprietary and
open-weight baselines are comparable.

Two access paths are supported:
  * direct provider endpoints with --model gpt4o / gemini / claude /
    qwen_vl_max / glm4v_plus / glm46v (set the matching *_API_KEY);
  * any OpenAI-compatible endpoint with --model gpt6sol / gemini4argon
    plus --base_url and --model_id (set GPT6_API_KEY / GEMINI4_API_KEY).

Usage:
  OPENAI_API_KEY=sk-xxx python eval_api.py --model gpt4o --max_samples 50
  API_BASE_URL=https://host/v1 GPT6_API_KEY=sk-xxx \
      python eval_api.py --model gpt6sol --model_id gpt-6-sol \
      --data_root path/to/ConcatBench --output ./results/api_test.json
"""

import os, sys, json, re, base64, argparse, io, time, random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import av
from PIL import Image
from tqdm import tqdm


# ── Config ────────────────────────────────────────────────────────────
DATA_ROOT = "path/to/ConcatBench"
N_FRAMES = 8
MAX_RETRIES = 3


def extract_frames(video_path, n=N_FRAMES):
    """Extract n frames uniformly from a video. Returns list of PIL Images."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    duration = float(stream.duration * stream.time_base) if stream.duration else 60.0
    n_frames = stream.frames or 100
    duration = max(duration, 0.1)
    timestamps = [duration * (i + 0.5) / n for i in range(n)]
    frames = []
    for ts in timestamps:
        container.seek(int(ts * av.time_base), stream=stream)
        for frame in container.decode(stream):
            img = frame.to_image()
            frames.append(img)
            break
    container.close()
    if len(frames) < n:
        frames += [frames[-1]] * (n - len(frames))
    return frames, duration


def image_to_b64(img, max_size=512):
    """Resize PIL image and encode as base64 JPEG data URL."""
    w, h = img.size
    scale = min(max_size / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ── API handlers ──────────────────────────────────────────────────────

def call_gpt4o(frames, question, api_key):
    """GPT-4o: send frames as image_url content blocks."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    content = [{"type": "text", "text": question}]
    for f in frames:
        b64 = image_to_b64(f)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": content}],
                max_tokens=256, temperature=0.0)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


def call_gemini(frames, question, api_key, video_path=None):
    """Gemini 1.5 Pro: send video file directly (best for video)."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-pro")
    if video_path and os.path.exists(video_path):
        # Upload video file (Gemini native video support)
        video_file = genai.upload_file(video_path)
        # Wait for processing
        while video_file.state.name == "PROCESSING":
            time.sleep(1)
            video_file = genai.get_file(video_file.name)
        contents = [video_file, question]
    else:
        # Fallback: images
        imgs = [f.resize((512, int(512*f.height/f.width))) if f.width > 512 else f
                for f in frames]
        contents = imgs + [question]
    for attempt in range(MAX_RETRIES):
        try:
            resp = model.generate_content(contents, generation_config={"max_output_tokens": 256, "temperature": 0.0})
            return resp.text.strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


def call_claude(frames, question, api_key):
    """Claude 3.5 Sonnet: send frames as base64 image blocks."""
    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)
    content = []
    for f in frames:
        b64 = image_to_b64(f)
        content.append({"type": "image", "source": {"type": "base64",
            "media_type": "image/jpeg", "data": b64}})
    content.append({"type": "text", "text": question})
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.messages.create(
                model="claude-3-5-sonnet-20241022", max_tokens=256,
                messages=[{"role": "user", "content": content}],
                temperature=0.0)
            return resp.content[0].text.strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


def call_qwen_vl_max(frames, question, api_key):
    """Qwen-VL-Max via DashScope API (multi-image)."""
    import requests
    content = []
    for f in frames:
        b64 = image_to_b64(f)
        content.append({"image": f"data:image/jpeg;base64,{b64}"})
    content.append({"text": question})
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "qwen-vl-max", "input": {"messages": [{"role": "user", "content": content}]}},
                timeout=180)
            data = resp.json()
            if "output" not in data:
                raise RuntimeError(f"DashScope error: {data}")
            msg = data["output"]["choices"][0]["message"]["content"]
            if isinstance(msg, list):
                return "".join(c.get("text", "") for c in msg)
            return str(msg)
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


def call_glm4v_plus(frames, question, api_key):
    """GLM-4V-Plus via Zhipu API (OpenAI-compatible)."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/")
    content = [{"type": "text", "text": question}]
    for f in frames:
        b64 = image_to_b64(f)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model="glm-4v-plus", messages=[{"role": "user", "content": content}],
                max_tokens=256, temperature=0.0)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


def compress_video(video_path, max_mb=15):
    """Compress video to under max_mb via ffmpeg. Returns (path, was_compressed)."""
    import subprocess, tempfile
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if size_mb <= max_mb:
        return video_path, False
    try:
        dur_str = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            timeout=15).decode().strip()
        dur = float(dur_str) if dur_str else 60.0
    except Exception:
        dur = 60.0
    target_br = int((max_mb * 8 * 1024 * 1024) / dur * 0.85)
    target_br = max(target_br, 200000)  # floor 200kbps
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-c:v", "libx264", "-b:v", str(target_br),
         "-c:a", "aac", "-b:a", "48k", "-vf", "scale=480:trunc(ow/a/2)*2",
         "-preset", "ultrafast", tmp.name],
        capture_output=True, timeout=120)
    if os.path.getsize(tmp.name) > 0:
        return tmp.name, True
    return video_path, False


def call_glm46v(frames, question, api_key):
    """GLM-4.6V via Zhipu API — 8-frame images, raw base64 (no data: prefix)."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url="https://open.bigmodel.cn/api/paas/v4/")
    content = [{"type": "text", "text": question}]
    for f in frames:
        b64 = image_to_b64(f)
        # GLM-4.6V expects raw base64, NOT "data:image/jpeg;base64,…"
        content.append({"type": "image_url", "image_url": {"url": b64}})
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model="glm-4.6v", messages=[{"role": "user", "content": content}],
                max_tokens=512, temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}})
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == MAX_RETRIES - 1: raise e
            time.sleep(2 ** attempt)


# ── OpenAI-compatible relay (aggregator) ─────────────────────────────
# `gpt6sol` / `gemini4argon` assume an OpenAI-compatible relay endpoint
# (POST {base_url}/chat/completions). Native video is sent as a `video_url`
# data URL so the model does its own frame sampling; if the relay rejects it,
# the call falls back to uniformly sampled frames and the actually-used input
# mode is recorded in the output JSON ('input_mode').

DEFAULT_MODEL_IDS = {
    'gpt6sol': os.environ.get('GPT6_MODEL_ID', 'gpt-6-sol'),
    'gpt6astra': os.environ.get('GPT6ASTRA_MODEL_ID', 'gpt-6-astra'),
    'gemini4argon': os.environ.get('GEMINI4_MODEL_ID', 'gemini-4-argon'),
    'gemini38flash': os.environ.get('GEMINI38_MODEL_ID', 'gemini-3.8-flash'),
}


def _video_data_url(video_path, max_mb=10, cache_dir=None):
    """Compress (if needed) and base64-encode a video file.

    Compressed videos are cached in `cache_dir` keyed by file stem + max_mb,
    so a video reused by several QA pairs is only compressed once.
    """
    orig_mb = os.path.getsize(video_path) / (1024 * 1024)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    cached = os.path.join(cache_dir, f'{stem}_c{max_mb}.mp4') if cache_dir else None
    if cached and os.path.exists(cached):
        path, compressed = cached, True
    else:
        path, compressed = video_path, False
        try:
            path, compressed = compress_video(video_path, max_mb=max_mb)
        except Exception as e:
            print(f'  [relay] compress failed ({type(e).__name__}: {e}); using original')
            path = video_path
        if compressed and cached:
            os.makedirs(cache_dir, exist_ok=True)
            try:
                os.replace(path, cached)
            except OSError:
                import shutil
                shutil.copy(path, cached)
            path = cached
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    print(f'  [relay] video {orig_mb:.1f} MB'
          f'{" -> compressed" if compressed else ""}'
          f' -> base64 {len(b64) / 1e6:.1f} MB')
    return f"data:video/mp4;base64,{b64}"


def _usage_dict(u):
    """Normalise an OpenAI usage object into a flat dict (tolerant of None)."""
    if u is None:
        return {}
    out = {}
    for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        v = getattr(u, k, None)
        if v is not None:
            out[k] = v
    details = getattr(u, 'completion_tokens_details', None)
    rt = getattr(details, 'reasoning_tokens', None) if details is not None else None
    if rt is not None:
        out['reasoning_tokens'] = rt
    return out


def call_relay(frames, question, api_key, base_url, model,
               video_path=None, video_mode='video', video_max_mb=10,
               n_frames=N_FRAMES, max_tokens=512, timeout=300, stream=False,
               video_cache_dir=None, extra_body=None):
    """Call an OpenAI-compatible relay. Returns a dict:
    {'text', 'input_mode' ('video'|'frames'), 'usage': {...}, 'fallback': bool}

    video_mode='video':  send the whole video, let the model sample frames.
    video_mode='frames': send `frames` JPEG images (n_frames uniform samples).
    If the video request fails, automatically retry once with frames.
    stream=True uses SSE so slow upstreams don't hit the CF 120s proxy timeout.
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url,
                    timeout=timeout, max_retries=0)
    stream_usage = os.environ.get('RELAY_STREAM_USAGE', '0') == '1'

    RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}

    def _is_retryable(e):
        status = getattr(e, 'status_code', None)
        if isinstance(status, int):
            return status in RETRYABLE_STATUS or status >= 500
        return type(e).__name__ in (
            'APIConnectionError', 'APITimeoutError', 'RemoteProtocolError',
            'ReadTimeout', 'ConnectError', 'ReadError', 'TimeoutException',
            'InternalServerError')

    def _call(content, retries=3):
        """retries=0 -> retry forever on retryable (5xx / network) errors.

        Non-retryable errors (4xx: bad model id, bad schema, ...) raise at once
        so the caller can fall back (video -> frames) or skip the sample.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                t0 = time.time()
                kwargs = dict(model=model, messages=[{"role": "user", "content": content}],
                              max_tokens=max_tokens, temperature=0.0)
                if extra_body:
                    kwargs['extra_body'] = extra_body
                usage = {}
                if stream:
                    if stream_usage:
                        kwargs['stream_options'] = {'include_usage': True}
                    resp = client.chat.completions.create(stream=True, **kwargs)
                    parts, reasoning, finish = [], [], None
                    for chunk in resp:
                        cu = getattr(chunk, 'usage', None)
                        if cu is not None:
                            usage = _usage_dict(cu)
                        if not chunk.choices:
                            continue
                        ch = chunk.choices[0]
                        if ch.delta:
                            if getattr(ch.delta, 'content', None):
                                parts.append(ch.delta.content)
                            rc = getattr(ch.delta, 'reasoning_content', None)
                            if rc:
                                reasoning.append(rc)
                        if ch.finish_reason:
                            finish = ch.finish_reason
                    text = ''.join(parts).strip()
                    if not text and reasoning:
                        print('  [relay] warning: content empty, using reasoning_content')
                        text = ''.join(reasoning).strip()
                    if not text:
                        print(f'  [relay] warning: empty response (finish_reason={finish})')
                else:
                    resp = client.chat.completions.create(**kwargs)
                    usage = _usage_dict(getattr(resp, 'usage', None))
                    msg = resp.choices[0].message
                    finish = resp.choices[0].finish_reason
                    text = (msg.content or '').strip()
                    if not text:
                        rc = getattr(msg, 'reasoning_content', None)
                        if rc:
                            print('  [relay] warning: content empty, using reasoning_content')
                            text = rc.strip()
                        else:
                            print(f'  [relay] warning: empty response '
                                  f'(finish_reason={finish})')
                print(f'  [relay] {time.time() - t0:.1f}s OK'
                      f'{" (stream)" if stream else ""}'
                      + (f' prompt={usage.get("prompt_tokens")} '
                         f'completion={usage.get("completion_tokens")}' if usage else ''))
                return text, usage, finish
            except Exception as e:
                retryable = _is_retryable(e)
                print(f'  [relay] attempt {attempt} failed '
                      f'({"retryable" if retryable else "fatal"}): '
                      f'{type(e).__name__}: {str(e)[:300]}')
                if not retryable:
                    raise
                if retries and attempt >= retries:
                    raise
                status = getattr(e, 'status_code', None)
                if isinstance(status, int) and status >= 500:
                    delay = min(30 * attempt, 300) + random.uniform(0, 10)
                else:
                    delay = min(5 * 2 ** min(attempt, 6), 300) + random.uniform(0, 3)
                cap = '' if retries == 0 else f'/{retries}'
                print(f'  [relay] backing off {delay:.0f}s then retrying '
                      f'(attempt {attempt + 1}{cap})')
                time.sleep(delay)

    if video_mode == 'video' and video_path and os.path.exists(video_path):
        try:
            content = [
                {"type": "video_url",
                 "video_url": {"url": _video_data_url(video_path, video_max_mb,
                                                      video_cache_dir)}},
                {"type": "text", "text": question},
            ]
            text, usage, finish = _call(content, 3)
            return {'text': text, 'input_mode': 'video', 'usage': usage,
                    'fallback': False, 'finish_reason': finish}
        except Exception as e:
            print(f'  [relay] video input failed ({type(e).__name__}); '
                  f'falling back to frames')

    if frames is None and video_path and os.path.exists(video_path):
        frames, _ = extract_frames(video_path, n=n_frames)
    content = [{"type": "text", "text": question}]
    for f in frames:
        b64 = image_to_b64(f)
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    text, usage, finish = _call(content, 0)
    return {'text': text, 'input_mode': 'frames', 'usage': usage,
            'fallback': video_mode == 'video', 'finish_reason': finish}


# ── Answer extraction ─────────────────────────────────────────────────

def extract_letter(text):
    text = text.strip()
    if len(text) == 1 and text.isalpha(): return text.upper()
    # Priority 0: explicit FINAL_ANSWER marker
    m = re.search(r'FINAL_ANSWER\s*:\s*([A-Fa-f])', text)
    if m: return m.group(1).upper()
    # Priority 1: explicit answer markers
    m = re.search(r'(?:answer\s*(?:is|:)?|choose|select|option|pick)\s*\(?([A-Fa-f])\)?', text, re.IGNORECASE)
    if m: return m.group(1).upper()
    # Priority 2: letter with period at end of text  (e.g. "...reasoning... E.")
    m = re.search(r'(?:^|\s)\(?([A-Fa-f])\)?\.\s*$', text)
    if m: return m.group(1).upper()
    # Priority 3: any standalone A-F letter
    letters = re.findall(r'\b([A-F])\b', text)
    if letters: return letters[-1]
    return text[:1].upper() if text else "?"


def extract_letter_set(text):
    """Multi-select extractor for emer_ov_mc (6 options A-F, may be multi-answer).

    Returns a normalised 'A,E' style set; falls back to single-letter logic.
    """
    text = text.strip()
    if not text:
        return "?"
    m = re.fullmatch(r'\s*([A-Fa-f](?:\s*[,;/&]\s*[A-Fa-f])*)\s*[.]?\s*', text)
    if m:
        letters = re.findall(r'[A-Fa-f]', m.group(1))
        return ','.join(sorted({x.upper() for x in letters}))
    m = re.search(r'(?i)(?:answer[s]?\s*(?:is|are|:)?|final_answer\s*:)\s*'
                  r'\**\(?([A-F](?:\s*(?:[,;/&]|and)\s*[A-F])*)\)?\**', text)
    if m:
        letters = re.findall(r'[A-F]', m.group(1).upper())
        return ','.join(sorted(set(letters)))
    m = re.search(r'([A-F](?:\s*,\s*[A-F])+)\s*\.?\s*$', text)
    if m:
        letters = re.findall(r'[A-F]', m.group(1))
        return ','.join(sorted(set(letters)))
    return extract_letter(text)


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


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=['gpt4o', 'gemini', 'claude', 'qwen_vl_max', 'glm4v_plus', 'glm46v',
                                 'gpt6sol', 'gpt6astra', 'gemini4argon', 'gemini38flash'])
    parser.add_argument('--max_samples', type=int, default=0,
                        help='Max samples after split filtering (0 = all)')
    parser.add_argument('--n_frames', type=int, default=N_FRAMES)
    parser.add_argument('--skip', type=int, default=0,
                        help='Skip first N samples (resume from checkpoint)')
    parser.add_argument('--data_root', type=str, default=DATA_ROOT)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--split_name', type=str, default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--base_url', type=str, default=os.environ.get('API_BASE_URL', ''),
                        help='OpenAI-compatible relay base URL, e.g. https://host/v1')
    parser.add_argument('--model_id', type=str, default=None,
                        help='Override the relay-side model ID')
    parser.add_argument('--video_mode', type=str, default='video',
                        choices=['video', 'frames'],
                        help='gpt6sol/gemini4argon: native video or uniform frames')
    parser.add_argument('--video_max_mb', type=int, default=10,
                        help='Compress native video below this size before base64')
    parser.add_argument('--request_timeout', type=int, default=300,
                        help='Per-request timeout (seconds) for relay calls')
    parser.add_argument('--stream', action='store_true',
                        help='Use SSE streaming (avoids CF 120s proxy timeout on slow upstreams)')
    parser.add_argument('--max_output_tokens', type=int, default=512,
                        help='max_tokens for relay calls')
    parser.add_argument('--video_cache_dir', type=str, default='./_video_cache',
                        help='Cache dir for compressed videos (set "" to disable)')
    parser.add_argument('--extra_body', type=str, default=None,
                        help='JSON dict passed as extra_body, e.g. \'{"reasoning_effort":"low"}\'')
    args = parser.parse_args()

    api_key = None
    if args.model == 'gpt4o':
        api_key = os.environ.get('OPENAI_API_KEY')
    elif args.model == 'gemini':
        api_key = os.environ.get('GOOGLE_API_KEY')
    elif args.model == 'claude':
        api_key = os.environ.get('ANTHROPIC_API_KEY')
    elif args.model == 'qwen_vl_max':
        api_key = os.environ.get('DASHSCOPE_API_KEY')
    elif args.model == 'glm4v_plus' or args.model == 'glm46v':
        api_key = os.environ.get('ZHIPU_API_KEY')
    elif args.model in ('gpt6sol', 'gpt6astra'):
        api_key = os.environ.get('GPT6_API_KEY') or os.environ.get('OPENAI_API_KEY')
    elif args.model in ('gemini4argon', 'gemini38flash'):
        api_key = os.environ.get('GEMINI4_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not api_key:
        raise RuntimeError(f"API key not set for {args.model}")

    if args.model in DEFAULT_MODEL_IDS:
        if not args.base_url:
            raise RuntimeError(
                f'{args.model} needs --base_url (or env API_BASE_URL) pointing to '
                f'the OpenAI-compatible relay, e.g. https://provider.example/v1')
        args.model_id = args.model_id or DEFAULT_MODEL_IDS[args.model]
        print(f'Relay: base_url={args.base_url}  model_id={args.model_id}  '
              f'video_mode={args.video_mode}')
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    # Load data
    qa_path = os.path.join(args.data_root, 'qa_4tag.json')
    meta_path = os.path.join(args.data_root, 'meta.json')
    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    meta_list = []
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta_list = json.load(f)

    total_available = len(qa_data)
    meta_aligned = meta_list  # aligned with the ORIGINAL qa_data order
    if args.split_file:
        split = json.load(open(args.split_file, 'r', encoding='utf-8'))
        keep = set(split['splits'][args.split_name])
        has_qidx = bool(qa_data) and 'qa_index' in qa_data[0]
        idxs = ([i for i, q in enumerate(qa_data) if q.get('qa_index', 0) in keep]
                if has_qidx else [i for i in sorted(keep) if i < len(qa_data)])
        qa_data = [qa_data[i] for i in idxs]
        meta_aligned = [meta_list[i] if i < len(meta_list) else {} for i in idxs]
    else:
        idxs = list(range(len(qa_data)))
    if args.max_samples:
        qa_data = qa_data[:args.max_samples]
        meta_aligned = meta_aligned[:args.max_samples]
        idxs = idxs[:args.max_samples]

    # ── Resume / skip support ──
    out_path = args.output or f'./api_{args.model}_8f.json'
    results = []
    type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    run_stats = {'n_calls': 0, 'fallbacks': 0,
                 'input_mode_counts': defaultdict(int), 'usage': {}}
    start_idx = args.skip
    done_idx = set()  # indices already completed in a previous run (gap-fill on resume)
    cur_model = args.model_id or args.model
    expected_mode = ('video' if (args.model in DEFAULT_MODEL_IDS
                                 and args.video_mode == 'video') else 'frames')

    if os.path.exists(out_path):
        with open(out_path, 'r', encoding='utf-8') as f:
            prev = json.load(f)
        prev_summary = prev.get('summary', {})
        prev_details = prev.get('details', [])
        if prev_details:
            prev_model = prev_summary.get('model')
            if prev_model and prev_model not in (cur_model, args.model):
                raise SystemExit(
                    f'Resume mismatch: {out_path} was produced for "{prev_model}", '
                    f'but this run is "{cur_model}". Use a different --output.')
            prev_modes = {r.get('input_mode') for r in prev_details
                          if r.get('input_mode')}
            if prev_modes:
                if expected_mode == 'frames' and 'video' in prev_modes:
                    raise SystemExit(
                        f'Resume mismatch: {out_path} contains native-video rows; '
                        f'this run is frames-only. Use a different --output.')
                if expected_mode == 'video' and prev_modes == {'frames'}:
                    raise SystemExit(
                        f'Resume mismatch: {out_path} was produced with frames; '
                        f'this run uses native video. Use a different --output.')
        # Restore results and stats
        for r in prev_details:
            results.append(r)
            if 'idx' in r:
                done_idx.add(r['idx'])
            pt = r.get('problem_type', 'free-form')
            type_stats[pt]['correct'] += r.get('acc', 0)
            type_stats[pt]['total'] += 1
            run_stats['n_calls'] += 1
            if r.get('input_mode'):
                run_stats['input_mode_counts'][r['input_mode']] += 1
            if r.get('fallback_to_frames'):
                run_stats['fallbacks'] += 1
            for k, v in (r.get('usage') or {}).items():
                run_stats['usage'][k] = run_stats['usage'].get(k, 0) + v
        # Auto-detect progress (done-set enables gap-filling of skipped samples)
        if prev_details and not args.skip:
            if done_idx:
                start_idx = len(done_idx)
            else:
                start_idx = max((r.get('idx', -1) for r in prev_details), default=-1) + 1
        print(f'Resume: {len(results)} results loaded from {out_path}, '
              f'starting at idx={start_idx}')

    # Apply skip (takes precedence over auto-resume)
    if args.skip:
        start_idx = args.skip
        results = []
        done_idx = set()
        type_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

    print(f'Model: {args.model}  |  Samples: {start_idx}→{len(qa_data)}  '
          f'|  Total available: {total_available}')

    def save_checkpoint():
        n = len(results)
        mean_acc = sum(r['acc'] for r in results) / n if n else 0
        summary = {
            'model': args.model_id or args.model,
            'model_id': args.model_id or args.model,
            'model_alias': args.model,
            'mean_accuracy': mean_acc,
            'per_problem_type': {pt: {'acc': c['correct']/c['total'] if c['total'] else 0,
                                      'n': c['total']} for pt, c in type_stats.items()},
            'total_samples': n,
            'input_mode_counts': dict(run_stats['input_mode_counts']),
            'fallbacks_to_frames': run_stats['fallbacks'],
            'video_mode': args.video_mode,
            'n_frames': args.n_frames,
            'attach_audio': getattr(args, 'attach_audio', 'none'),
            'usage': run_stats['usage'],
        }
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'details': results}, f, indent=2,
                      ensure_ascii=False)

    for idx, item in enumerate(tqdm(qa_data, desc=args.model, initial=start_idx)):
        if done_idx:
            if idx in done_idx:
                continue
        elif idx < start_idx:
            continue
        try:
            video_abs = os.path.join(args.data_root, item['video'])
            if not os.path.exists(video_abs):
                continue

            # GT
            sol = item.get('solution', '')
            m = re.search(r'<answer>\s*(\S+)\s*</answer>', sol)
            gt = m.group(1).strip().upper() if m else sol.strip()

            pt = item.get('problem_type', 'free-form')
            # Options must be shown for EVERY option-bearing question type
            # (Event Sequence / AV Event Alignment / Context understanding /
            #  Reasoning / Inference / Comparative all carry options too).
            opts = item.get('options') or []
            if opts:
                q = item['problem'] + ' Options:\n' + '\n'.join(opts)
                if pt == 'emer_ov_mc':
                    q += (' Please provide only the single or multiple option letters '
                          '(e.g., A for single option or A,E for multi option).')
                else:
                    q += ' Please answer with the option letter only.'
            elif pt == 'judge':
                q = item['problem'] + ' Please answer Yes or No.'
            else:
                q = item['problem']

            if args.model == 'glm46v' and pt != 'judge':
                q += ' End your response with "FINAL_ANSWER: X" where X is your chosen letter.'

            meta = meta_aligned[idx] if idx < len(meta_aligned) else {}
            native_video = (args.model in DEFAULT_MODEL_IDS
                            and args.video_mode == 'video')
            frames = None
            dur = 0.0
            if not native_video:
                frames, dur = extract_frames(video_abs, n=args.n_frames)
            td = meta.get('total_duration') or dur
            if native_video:
                prompt = (f"Here is a video ({td:.0f}s total).\n{q}" if td
                          else f"Here is a video.\n{q}")
            else:
                prompt = f"Here are {args.n_frames} frames from a {td:.0f}s video.\n{q}"

            input_mode = 'frames'
            usage_this, fallback_this, finish_this = {}, False, None
            if args.model == 'gpt4o':
                output = call_gpt4o(frames, prompt, api_key)
            elif args.model == 'gemini':
                output = call_gemini(frames, prompt, api_key, video_abs)
            elif args.model == 'claude':
                output = call_claude(frames, prompt, api_key)
            elif args.model == 'qwen_vl_max':
                output = call_qwen_vl_max(frames, prompt, api_key)
            elif args.model == 'glm4v_plus':
                output = call_glm4v_plus(frames, prompt, api_key)
            elif args.model == 'glm46v':
                output = call_glm46v(frames, prompt, api_key)
            elif args.model in DEFAULT_MODEL_IDS:
                res = call_relay(
                    frames, prompt, api_key,
                    base_url=args.base_url,
                    model=args.model_id,
                    video_path=video_abs,
                    video_mode=args.video_mode,
                    video_max_mb=args.video_max_mb,
                    n_frames=args.n_frames,
                    timeout=args.request_timeout,
                    stream=args.stream,
                    max_tokens=args.max_output_tokens,
                    video_cache_dir=args.video_cache_dir or None,
                    extra_body=extra_body)
                output = res['text']
                input_mode = res['input_mode']
                usage_this = res['usage']
                fallback_this = res['fallback']
                finish_this = res.get('finish_reason')
                run_stats['n_calls'] += 1
                run_stats['input_mode_counts'][input_mode] += 1
                if res['fallback']:
                    run_stats['fallbacks'] += 1
                for k, v in res['usage'].items():
                    run_stats['usage'][k] = run_stats['usage'].get(k, 0) + v

            pred = (extract_letter_set(output) if pt == 'emer_ov_mc'
                    else extract_letter(output))
            if pt == 'judge':
                m_yn = re.search(r'\b(yes|no)\b', output, re.IGNORECASE)
                pred = m_yn.group(1).upper() if m_yn else pred
            acc = answer_acc_normalized(pred, gt, pt)
            type_stats[pt]['correct'] += acc
            type_stats[pt]['total'] += 1
            results.append({'idx': idx,
                            'qa_index': idxs[idx] if idx < len(idxs) else idx,
                            'video': item['video'], 'problem_type': pt,
                            'gt_answer': gt, 'pred_answer': pred, 'acc': acc,
                            'input_mode': input_mode,
                            'fallback_to_frames': fallback_this,
                            'finish_reason': finish_this,
                            'truncated': finish_this == 'length',
                            'usage': usage_this,
                            'output': output})
            save_checkpoint()
        except Exception as e:
            import traceback
            print(f'  [SKIP] {idx}: {e}')
            traceback.print_exc()
            time.sleep(5)
            continue

    n = len(results)
    mean_acc = sum(r['acc'] for r in results) / n if n else 0
    print(f'\n{"="*60}')
    print(f'{args.model} (n={n})  Mean Acc: {mean_acc:.4f}')
    for pt, c in sorted(type_stats.items()):
        a = c['correct'] / c['total'] if c['total'] else 0
        print(f'  {pt:25s}: {a:.4f} ({c["correct"]}/{c["total"]})')

    save_checkpoint()
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
