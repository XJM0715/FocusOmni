"""
Grid image generator: project video timeline onto a K×K spatial grid.

Core idea from Grid-VidLM (Wang et al.): reformulate temporal grounding as
spatial visual search. Instead of scanning frames sequentially, the model
perceives the entire timeline at a glance through a composite grid image.

Each cell shows one representative frame with a time-range label overlaid.
"""

import os
import json
import subprocess
import tempfile
import shutil

from PIL import Image, ImageDraw, ImageFont


def get_video_duration(video_path):
    """Get video duration in seconds using av, falling back to ffprobe."""
    try:
        import av
        container = av.open(video_path)
        vs = next((s for s in container.streams if s.type == 'video'), None)
        if vs and vs.duration:
            dur = float(vs.duration * vs.time_base)
            container.close()
            return dur
        container.close()
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", video_path],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            probe = json.loads(result.stdout)
            return float(probe["format"]["duration"])
    except Exception:
        pass
    return 60.0


def extract_frame(video_path, timestamp, output_path, size=340):
    """Extract a single frame at `timestamp` seconds, resized to `size`×`size`."""
    cmd = [
        "ffmpeg", "-y", "-ss", str(timestamp),
        "-i", video_path, "-vframes", "1", "-q:v", "2",
        "-vf", (f"scale={size}:{size}:force_original_aspect_ratio=increase,"
                f"crop={size}:{size}"),
        output_path,
    ]
    subprocess.run(cmd, capture_output=True, timeout=30)


def _load_font(size=18):
    """Try to load a reasonable font; fall back to PIL default."""
    candidates = [
        "arial.ttf", "Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def generate_grid(video_path, K=3, cell_size=340, output_dir=None,
                  time_start=None, time_end=None):
    """
    Generate a K×K grid image from a video.

    The video is divided into N = K² uniform segments. One representative
    frame is sampled from the midpoint of each segment. The frames are
    arranged row-major into a composite image, with time-range labels
    drawn above each cell.

    Args:
        video_path: path to the video file
        K: grid size (default 3 → 3×3 = 9 cells)
        cell_size: width/height in pixels of each cell frame
        output_dir: directory to save the grid image (default: same as video)
        time_start: start time in seconds for the sampling window
        time_end: end time in seconds (default: full video duration)

    Returns:
        (grid_image_path, cells, window_duration)
        cells: list of {index, row, col, start, end} dicts
    """
    full_duration = get_video_duration(video_path)
    t_start = time_start if time_start is not None else 0.0
    t_end = time_end if time_end is not None else full_duration
    t_start = max(0.0, t_start)
    t_end = min(full_duration, t_end)
    window_dur = t_end - t_start
    N = K * K
    seg_dur = window_dur / N

    tmpdir = tempfile.mkdtemp(prefix="grid_")
    frame_paths = []
    cells = []

    # ── Extract frames ──
    for i in range(N):
        start = t_start + i * seg_dur
        end = t_start + (i + 1) * seg_dur
        mid = (start + end) / 2

        fpath = os.path.join(tmpdir, f"cell_{i:02d}.jpg")
        extract_frame(video_path, mid, fpath, size=cell_size)
        frame_paths.append(fpath)
        cells.append({
            "index": i,
            "row": i // K, "col": i % K,
            "start": round(start, 1),
            "end": round(end, 1),
        })

    # ── Composite grid image ──
    label_h = 40
    canvas_w = K * cell_size
    canvas_h = K * (cell_size + label_h)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(size=16)

    for c in cells:
        i, row, col = c["index"], c["row"], c["col"]
        x0 = col * cell_size
        y0 = row * (cell_size + label_h)

        # Paste frame below the label
        try:
            frame = Image.open(frame_paths[i])
            canvas.paste(frame, (x0, y0 + label_h))
        except Exception:
            pass

        # Cell border
        draw.rectangle(
            [x0, y0, x0 + cell_size - 1, y0 + cell_size + label_h - 1],
            outline=(60, 60, 60), width=1,
        )

        # Time label
        label = f"{c['start']:.0f}s – {c['end']:.0f}s"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        tx = x0 + (cell_size - tw) // 2
        ty = y0 + (label_h - (bbox[3] - bbox[1])) // 2
        draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    # ── Save ──
    if output_dir is None:
        output_dir = os.path.dirname(video_path) or "."
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(video_path))[0]
    if t_start != 0.0 or t_end != full_duration:
        out_path = os.path.join(
            output_dir,
            f"{basename}_grid{K}x{K}_r{t_start:.0f}_{t_end:.0f}.jpg",
        )
    else:
        out_path = os.path.join(output_dir, f"{basename}_grid{K}x{K}.jpg")
    canvas.save(out_path, quality=92)

    # Cleanup
    shutil.rmtree(tmpdir, ignore_errors=True)

    return out_path, cells, full_duration


def build_time_mapping(cells):
    """Build a text description of the grid's time-to-cell mapping."""
    lines = ["Grid cells (row-major: left-to-right, top-to-bottom):"]
    K = max(c["row"] for c in cells) + 1
    for c in cells:
        lines.append(
            f"  cell[{c['index']}] (row{c['row']},col{c['col']})"
            f"  →  {c['start']:.0f}s – {c['end']:.0f}s"
        )
    return "\n".join(lines)
