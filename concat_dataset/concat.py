
import os
import json
import random
import subprocess
import argparse
from collections import defaultdict
from tqdm import tqdm

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False



def get_video_info(video_path):
    info = {
        "duration": None, "has_video": False, "has_audio": False,
        "video_codec": None, "audio_codec": None,
        "width": None, "height": None,
    }
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-show_format", video_path],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            return info
        probe = json.loads(result.stdout)
        fmt_duration = probe.get("format", {}).get("duration")
        if fmt_duration:
            info["duration"] = float(fmt_duration)
        for stream in probe.get("streams", []):
            codec_type = stream.get("codec_type", "")
            codec_name = stream.get("codec_name", "")
            if codec_type == "video":
                info["has_video"] = True
                info["video_codec"] = codec_name
                info["width"] = stream.get("width")
                info["height"] = stream.get("height")
                if info["duration"] is None and "duration" in stream:
                    info["duration"] = float(stream["duration"])
            elif codec_type == "audio":
                info["has_audio"] = True
                info["audio_codec"] = codec_name
    except Exception as e:
        print(f"  [Warning] get_video_info error for {video_path}: {e}")
    return info


def get_duration_cached(video_path, cache):
    if video_path not in cache:
        info = get_video_info(video_path)
        cache[video_path] = info["duration"]
    return cache[video_path]


def concat_videos(paths, output_path, target_resolution="auto", timeout=1800):
    TARGET_FPS    = "25"
    TARGET_SR     = "44100"
    TARGET_LAYOUT = "stereo"
    n = len(paths)

    infos = []
    for path in paths:
        info = get_video_info(path)
        if info["duration"] is None:
            print(f"  [Warning] Cannot get duration: {path}")
            return None
        infos.append(info)

    durations = [info["duration"] for info in infos]

    if target_resolution == "auto":
        best_res, best_pixels = None, 0
        for info in infos:
            w, h = info.get("width"), info.get("height")
            if w and h and w * h > best_pixels:
                best_pixels = w * h
                best_res = f"{w}:{h}"
        res = best_res or "1280:720"
    else:
        res = target_resolution.replace("x", ":")

    w, h = res.split(":")
    print(f"  [Info] Clips={n}, Target resolution: {w}x{h}")

    inputs = []
    for path in paths:
        inputs += ["-i", path]

    filter_parts = []
    v_labels, a_labels = [], []

    for i, info in enumerate(infos):
        dur = durations[i]
        v_lbl, a_lbl = f"v{i}", f"a{i}"

        if info["has_video"]:
            filter_parts.append(
                f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"setsar=1,fps={TARGET_FPS}[{v_lbl}]"
            )
        else:
            filter_parts.append(
                f"color=black:size={w}x{h}:duration={dur}:rate={TARGET_FPS}[{v_lbl}]"
            )

        if info["has_audio"]:
            filter_parts.append(
                f"[{i}:a]aresample={TARGET_SR},"
                f"aformat=channel_layouts={TARGET_LAYOUT}[{a_lbl}]"
            )
        else:
            filter_parts.append(
                f"aevalsrc=0:channel_layout={TARGET_LAYOUT}"
                f":duration={dur}:sample_rate={TARGET_SR}[{a_lbl}]"
            )

        v_labels.append(f"[{v_lbl}]")
        a_labels.append(f"[{a_lbl}]")

    interleaved = "".join(v_labels[i] + a_labels[i] for i in range(n))
    filter_parts.append(
        f"{interleaved}concat=n={n}:v=1:a=1[outv][outa]"
    )
    filter_complex = "; ".join(filter_parts)

    cmd = [
        "ffmpeg", *inputs,
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
        "-movflags", "+faststart",
        "-y", output_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            print(f"  [Warning] ffmpeg failed:\n{result.stderr[-800:]}")
            return None
        return durations
    except subprocess.TimeoutExpired:
        print(f"  [Warning] ffmpeg timeout ({timeout}s)")
        return None
    except Exception as e:
        print(f"  [Warning] concat error: {e}")
        return None


def load_json_or_jsonl(path):
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    elif path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def _extract_video_path(item):
    for key in ("video", "path", "video_path", "file", "filename"):
        val = item.get(key)
        if val and isinstance(val, str):
            return val
    return None


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v", ".ts", ".wmv"}


def load_extra_videos(extra_config_path):
    """
    Read the YAML config, return the filler video pool:
        [ {"abs_path": "...", "rel_path": "...", "data_root": "..."}, ... ]
    """
    if not HAS_YAML:
        raise ImportError("pyyaml is required: pip install pyyaml")

    with open(extra_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pool = []
    for ds in cfg.get("datasets", []):
        json_path  = ds["json_path"]
        data_root  = ds["data_root"]

        if not os.path.exists(json_path):
            print(f"  [Warning] Extra dataset json not found, skip: {json_path}")
            continue

        records = load_json_or_jsonl(json_path)
        added = 0
        skipped_non_video = 0
        for item in records:
            rel = _extract_video_path(item)
            if not rel:
                continue
            ext = os.path.splitext(rel)[-1].lower()
            if ext not in VIDEO_EXTENSIONS:
                skipped_non_video += 1
                continue
            abs_p = os.path.join(data_root, rel)
            pool.append({
                "abs_path": abs_p,
                "rel_path": rel,
                "data_root": data_root,
            })
            added += 1

        print(f"  [Info] Loaded {added} filler videos from {json_path}"
              f"  (skipped {skipped_non_video} non-video entries)")

    print(f"[Info] Total filler pool size: {len(pool)}")
    return pool



def _expand_answer_letter(item):
    """
    Daily-Omni / WorldSense answers are letters (A/B/C/D),
    candidates are ["A. xxx", "B. xxx", ...].
    Expand the letter into the full choice text for the solution field.
    Return the original letter when no match is found.
    """
    answer_letter = item.get("answer", item.get("Answer", "")).strip()
    candidates = item.get("candidates", item.get("Choice", []))
    if not candidates:
        return answer_letter
    for c in candidates:
        if c.strip().startswith(answer_letter + ".") or c.strip().startswith(answer_letter + " "):
            return c.strip()
    return answer_letter


def load_worldsense(qa_path, video_root):

    data = load_json_or_jsonl(qa_path)
    records = []
    skipped_no_task = 0
    for video_id, item in data.items():
        if not isinstance(item, dict):
            continue

        video_file = video_id + ".mp4"
        abs_path = os.path.join(video_root, video_file)

        dur_str = item.get("video_duration", "0s")
        try:
            duration = float(dur_str.rstrip("s")) if dur_str.endswith("s") else float(dur_str)
        except ValueError:
            duration = None

        has_any_task = False
        i = 0
        while True:
            task = item.get(f"task{i}")
            if not task:
                break
            has_any_task = True
            question = task.get("question", "")
            answer_letter = task.get("answer", "")
            candidates = task.get("candidates", [])
            solution = _expand_answer_letter({
                "answer": answer_letter,
                "candidates": candidates,
            })

            records.append({
                "_source": "WorldSense",
                "_video_id": video_id,
                "_abs_path": abs_path,
                "_rel_path": video_file,
                "_duration": duration,
                "problem": question,
                "solution": solution,
                "problem_type": task.get("task_type", task.get("task_domain", "video")),
                "data_type": "video",
                "options": candidates,
            })
            i += 1

        if not has_any_task:
            skipped_no_task += 1

    print(f"[Info] WorldSense: {len(records)} records loaded"
          f"  (skipped {skipped_no_task} entries without any task)")
    return records


def load_dailyomni(qa_path, video_root):
    """
    Daily-Omni qa.json format (a list):
        { "Question": "...", "Choice": [...], "Answer": "B",
          "video_id": "Ec_lQgZ9wlg", "Type": "...", "video_duration": "30s" }
    """
    data = load_json_or_jsonl(qa_path)
    records = []
    for item in data:
        if not isinstance(item, dict):
            continue
        video_id = item.get("video_id", "")
        video_file = f"{video_id}/{video_id}_video.mp4"
        abs_path = os.path.join(video_root, video_file)
        question = item.get("Question", "")
        solution = _expand_answer_letter({
            "answer": item.get("Answer", ""),
            "candidates": item.get("Choice", []),
        })
        dur_str = item.get("video_duration", "0s")
        try:
            duration = float(dur_str.rstrip("s")) if isinstance(dur_str, str) and dur_str.endswith("s") else float(dur_str)
        except (ValueError, TypeError):
            duration = None

        records.append({
            "_source": "Daily-Omni",
            "_video_id": video_id,
            "_abs_path": abs_path,
            "_rel_path": video_file,
            "_duration": duration,
            "problem": question,
            "solution": solution,
            "problem_type": item.get("Type", item.get("problem_type", "video")),
            "data_type": "video",
            "options": item.get("Choice", []),
        })
    print(f"[Info] Daily-Omni: {len(records)} records loaded")
    return records


def _collect_filler_pool(source_records, extra_pool):

    seen = set()
    pool = []
    for v in (extra_pool or []):
        if v["abs_path"] not in seen:
            seen.add(v["abs_path"])
            pool.append(v)
    for rec in source_records:
        p = rec["_abs_path"]
        if p not in seen:
            seen.add(p)
            pool.append({
                "abs_path": p,
                "rel_path": rec["_rel_path"],
            })
    return pool


def _pick_fillers_for_budget(filler_pool, budget_seconds, num_needed, rng, duration_cache):

    if num_needed <= 0 or not filler_pool:
        return []

    candidates = list(range(len(filler_pool)))
    rng.shuffle(candidates)

    chosen = []
    used = 0.0
    for idx in candidates:
        if len(chosen) >= num_needed:
            break
        v = filler_pool[idx]
        dur = get_duration_cached(v["abs_path"], duration_cache)
        if dur is None:
            continue
        if used + dur <= budget_seconds:
            chosen.append(v)
            used += dur

    return chosen


def build_concat_dataset(
    src_data_path,
    src_video_root,
    output_dir,
    max_groups,
    min_clips,
    max_clips,
    seed,
    ask_all,
    question_position,
    target_resolution="auto",
    timeout=1800,
    extra_pool=None,
    worldsense_records=None,
    dailyomni_records=None,
    max_total_duration=120,
    duration_cache=None,
):
    video_out_dir = os.path.join(output_dir, "videos")
    os.makedirs(video_out_dir, exist_ok=True)

    if duration_cache is None:
        duration_cache = {}

    raw_data = load_json_or_jsonl(src_data_path)
    print(f"[Info] Loaded {len(raw_data)} IntentBench samples from {src_data_path}")

    source_records = []
    for item in raw_data:
        rel_path = item.get("video", item.get("path", ""))
        source_records.append({
            "_source": "IntentBench",
            "_video_id": None,
            "_abs_path": os.path.join(src_video_root, rel_path),
            "_rel_path": rel_path,
            "_duration": None, 
            "problem": item["problem"],
            "solution": item["solution"],
            "problem_type": item.get("problem_type", "video"),
            "data_type": item.get("data_type", "video"),
            "options": item.get("options", []),
        })
    print(f"[Info] IntentBench normalized: {len(source_records)} records")

    if worldsense_records:
        source_records.extend(worldsense_records)
    if dailyomni_records:
        source_records.extend(dailyomni_records)
    print(f"[Info] Total source records (all datasets): {len(source_records)}")

    filler_pool = _collect_filler_pool(source_records, extra_pool)
    print(f"[Info] Filler pool size: {len(filler_pool)}")

    use_extra = extra_pool is not None and len(extra_pool) > 0
    if use_extra:
        print(f"[Info] Extra-filler mode ON — filler pool includes external datasets")
    else:
        print(f"[Info] Extra-filler mode OFF — source videos only as mutual fillers")

    MULTI_Q_SOURCES = {"IntentBench", "Daily-Omni", "WorldSense"}
    video_questions = defaultdict(list)
    for rec in source_records:
        if rec["_source"] in MULTI_Q_SOURCES:
            video_questions[rec["_abs_path"]].append(rec)

    if video_questions:
        multi_q = sum(1 for v in video_questions.values() if len(v) > 1)
        total_q = sum(len(v) for v in video_questions.values())
        print(f"[Info] Multi-Q sources: {len(video_questions)} unique videos, "
              f"{multi_q} with >1 question, "
              f"max {max(len(v) for v in video_questions.values())} q/video, "
              f"{total_q} total questions")

    dedup_records = []
    seen_videos = set()
    for rec in source_records:
        if rec["_source"] in MULTI_Q_SOURCES:
            if rec["_abs_path"] not in seen_videos:
                seen_videos.add(rec["_abs_path"])
                dedup_records.append(rec)
        else:
            dedup_records.append(rec)
    print(f"[Info] After dedup: {len(dedup_records)} group candidates "
          f"(was {len(source_records)})")
    source_records = dedup_records

    samples_by_src = {}
    for rec in source_records:
        samples_by_src.setdefault(rec["_source"], []).append(rec["_abs_path"])
    for src_name, paths in samples_by_src.items():
        n_exist = sum(1 for p in paths[:20] if os.path.exists(p))
        print(f"[Diag] {src_name}: {n_exist}/{min(len(paths), 20)} sample paths exist")
        for p in paths[:3]:
            print(f"       {p}  ->  exists={os.path.exists(p)}")

    rng = random.Random(seed)

    shuffled_src = source_records.copy()
    rng.shuffle(shuffled_src)
    if max_groups:
        shuffled_src = shuffled_src[:max_groups]

    groups = []
    skipped_duration = 0
    for src_rec in tqdm(shuffled_src, desc="Building groups"):
        asked_dur = get_duration_cached(src_rec["_abs_path"], duration_cache)
        if asked_dur is None:
            skipped_duration += 1
            continue
        if asked_dur >= max_total_duration:
            skipped_duration += 1
            continue

        budget = max_total_duration - asked_dur

        n_filler_candidates = list(range(max_clips - 1, min_clips - 2, -1))

        chosen_fillers = None
        for nf in n_filler_candidates:
            if nf < 0:
                nf = 0
            chosen_fillers = _pick_fillers_for_budget(
                filler_pool, budget, nf, rng, duration_cache
            )
            if nf == 0 or len(chosen_fillers) > 0:
                break

        if chosen_fillers is None:
            chosen_fillers = []

        n_filler = len(chosen_fillers)
        total_clips = n_filler + 1
        if total_clips < min_clips:
            skipped_duration += 1
            continue

        ib_pos = rng.randint(0, n_filler)

        clips = []
        fi = 0
        for slot in range(total_clips):
            if slot == ib_pos:
                clips.append({
                    "type": "ib",
                    "item": src_rec,
                    "abs_path": src_rec["_abs_path"],
                    "rel_path": src_rec["_rel_path"],
                })
            else:
                filler = chosen_fillers[fi]; fi += 1
                clips.append({
                    "type": "filler",
                    "abs_path": filler["abs_path"],
                    "rel_path": filler["rel_path"],
                    **({"data_root": filler.get("data_root")} if filler.get("data_root") else {}),
                })
        groups.append(clips)

    size_dist = {}
    for g in groups:
        size_dist[len(g)] = size_dist.get(len(g), 0) + 1
    print(f"[Info] Will process {len(groups)} groups, "
          f"size distribution: {dict(sorted(size_dist.items()))}"
          f"  (skipped {skipped_duration} due to duration / missing video)")

    qa_records   = []
    meta_records = []
    skipped      = 0

    for idx, clips in enumerate(tqdm(groups, desc="Processing groups")):

        missing = False
        for clip in clips:
            if not os.path.exists(clip["abs_path"]):
                print(f"  [Skip] Video not found: {clip['abs_path']}")
                missing = True
                break
        if missing:
            skipped += 1
            continue

        abs_paths = [c["abs_path"] for c in clips]
        concat_filename = f"concat_{idx:05d}.mp4"
        concat_abs_path = os.path.join(video_out_dir, concat_filename)

        if os.path.exists(concat_abs_path):
            durations = []
            ok = True
            for p in abs_paths:
                info = get_video_info(p)
                if info["duration"] is None:
                    ok = False; break
                durations.append(info["duration"])
            if not ok:
                skipped += 1
                continue
        else:
            durations = concat_videos(
                abs_paths, concat_abs_path,
                target_resolution=target_resolution,
                timeout=timeout,
            )
            if durations is None:
                skipped += 1
                continue

        segment_intervals = []
        cursor = 0.0
        for dur in durations:
            segment_intervals.append([round(cursor, 3), round(cursor + dur, 3)])
            cursor += dur
        total_duration = round(cursor, 3)

        ib_positions = [i for i, c in enumerate(clips) if c["type"] == "ib"]

        for pos in ib_positions:
            asked_clip = clips[pos]
            asked_item = asked_clip.get("item", {})
            video_abs = asked_clip["abs_path"]

            if asked_item.get("_source") in MULTI_Q_SOURCES and video_abs in video_questions:
                questions = video_questions[video_abs]
            else:
                questions = [asked_item]

            for q_item in questions:
                qa_record = {
                    "video": os.path.join("videos", concat_filename),
                    "data_type": q_item.get("data_type", "video"),
                    "problem": q_item["problem"],
                    "problem_type": q_item["problem_type"],
                    "solution": q_item["solution"],
                }
                if "options" in q_item and q_item["options"]:
                    qa_record["options"] = q_item["options"]

                meta_record = {
                    "qa_index": len(qa_records),
                    "group_index": idx,
                    "num_clips": len(clips),
                    "asked_clip_index": pos,
                    "asked_segment_interval": segment_intervals[pos],
                    "total_duration": total_duration,
                    "segment_intervals": segment_intervals,
                    "durations": [round(d, 3) for d in durations],
                    "concat_video": os.path.join("videos", concat_filename),
                    "source_dataset": q_item.get("_source", asked_item.get("_source", "IntentBench")),
                    "source_clips": [
                        {
                            "type": c["type"],
                            "rel_path": c["rel_path"],
                            **({"data_root": c["data_root"]} if "data_root" in c else {}),
                        }
                        for c in clips
                    ],
                    "original_sample": {k: v for k, v in q_item.items()
                                        if not k.startswith("_")},
                }

                qa_records.append(qa_record)
                meta_records.append(meta_record)

    qa_path   = os.path.join(output_dir, "qa.json")
    meta_path = os.path.join(output_dir, "meta.json")
    with open(qa_path,   "w", encoding="utf-8") as f:
        json.dump(qa_records,   f, indent=2, ensure_ascii=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_records, f, indent=2, ensure_ascii=False)

    asked_intervals = [m["asked_segment_interval"] for m in meta_records]
    asked_starts    = [iv[0] for iv in asked_intervals]
    total_durs      = [m["total_duration"] for m in meta_records]

    source_counts = defaultdict(int)
    for m in meta_records:
        source_counts[m.get("source_dataset", "IntentBench")] += 1

    print(f"\n{'='*50}")
    print(f"[Done] Output directory  : {output_dir}")
    print(f"       Concat videos     : {len(groups)}")
    print(f"       qa.json           : {len(qa_records)} records")
    if len(groups) > 0:
        print(f"       QA / video ratio  : {len(qa_records)/len(groups):.1f}x")
    print(f"       Source distribution: {dict(source_counts)}")
    print(f"       Skipped groups    : {skipped}")
    if asked_starts:
        print(f"       Asked start (s)  : min={min(asked_starts):.1f}  "
              f"max={max(asked_starts):.1f}  "
              f"avg={sum(asked_starts)/len(asked_starts):.1f}")
    if total_durs:
        print(f"       Total dur   (s)  : min={min(total_durs):.1f}  "
              f"max={max(total_durs):.1f}  "
              f"avg={sum(total_durs)/len(total_durs):.1f}")
    print(f"{'='*50}\n")

    return qa_records, meta_records


def main():
    parser = argparse.ArgumentParser(
        description="Pre-process multi-source video dataset: concat with random filler clips"
    )
    parser.add_argument("--data-root",    type=str, default=".")
    parser.add_argument("--output-dir",   type=str, required=True)
    parser.add_argument("--extra-config", type=str, default=None,
                        help="YAML file listing external filler datasets (see the example at the top of this file)")
    parser.add_argument("--max-groups",   type=int, default=100)
    parser.add_argument("--min-clips",    type=int, default=2)
    parser.add_argument("--max-clips",    type=int, default=5)
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--ask-all",      action="store_true",
                        help="In IB-only mode, generate QA for every clip (no effect in multi-source mode)")
    parser.add_argument("--question-position", type=str, default=None)
    parser.add_argument("--src-qa",        type=str, default=None)
    parser.add_argument("--src-video-root",type=str, default=None)
    parser.add_argument("--target-resolution", type=str, default="auto")
    parser.add_argument("--timeout",       type=int, default=1800)
    parser.add_argument("--max-total-duration", type=float, default=120,
                        help="Max total duration of the concatenated video, in seconds (default 120)")
    # WorldSense
    parser.add_argument("--worldsense-qa", type=str, default=None,
                        help="Path to WorldSense qa.json")
    parser.add_argument("--worldsense-video-root", type=str, default=None,
                        help="WorldSense video directory")
    # Daily-Omni
    parser.add_argument("--dailyomni-qa", type=str, default=None,
                        help="Path to Daily-Omni qa.json")
    parser.add_argument("--dailyomni-video-root", type=str, default=None,
                        help="Daily-Omni video directory")
    args = parser.parse_args()

    src_qa = args.src_qa or os.path.join(
        args.data_root, "IntentBench", "qa.json"
    )
    src_video_root = args.src_video_root or os.path.join(
        args.data_root, "IntentBench", "videos"
    )

    extra_pool = None
    if args.extra_config:
        extra_pool = load_extra_videos(args.extra_config)

    worldsense_records = None
    dailyomni_records = None

    if args.worldsense_qa:
        ws_video_root = args.worldsense_video_root or os.path.join(
            os.path.dirname(args.worldsense_qa), "videos"
        )
        worldsense_records = load_worldsense(args.worldsense_qa, ws_video_root)

    if args.dailyomni_qa:
        do_video_root = args.dailyomni_video_root or os.path.join(
            os.path.dirname(args.dailyomni_qa), "videos"
        )
        dailyomni_records = load_dailyomni(args.dailyomni_qa, do_video_root)

    build_concat_dataset(
        src_data_path=src_qa,
        src_video_root=src_video_root,
        output_dir=args.output_dir,
        max_groups=args.max_groups,
        min_clips=args.min_clips,
        max_clips=args.max_clips,
        seed=args.seed,
        ask_all=args.ask_all,
        question_position=args.question_position,
        target_resolution=args.target_resolution,
        timeout=args.timeout,
        extra_pool=extra_pool,
        worldsense_records=worldsense_records,
        dailyomni_records=dailyomni_records,
        max_total_duration=args.max_total_duration,
    )


if __name__ == "__main__":
    main()
