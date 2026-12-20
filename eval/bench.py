"""Load the released ConcatBench split without changing the annotation order."""

import hashlib
import json
import math
from pathlib import Path


CONCAT_DIR = Path(__file__).resolve().parents[1] / "concat_dataset"
DEFAULT_SPLIT = CONCAT_DIR / "split_v2_70_10_20.json"
MANIFEST = CONCAT_DIR / "manifest.json"


def read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def load_questions(data_root):
    root = Path(data_root)
    for name in ("qa_4tag.json", "qa.json", "qa_concat_v2.json"):
        path = root / name
        if path.is_file():
            return read_json(path)
    raise FileNotFoundError(f"No ConcatBench QA file found in {root}")


def question_digest(item):
    question = [item["problem"], item["problem_type"], item.get("options") or []]
    return hashlib.sha256(json.dumps(question, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_concat(data_root, split_file, split_name, max_samples=0):
    questions = load_questions(data_root)
    metadata_path = Path(data_root) / "meta.json"
    release = Path(split_file).resolve() == DEFAULT_SPLIT
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
    elif release:
        metadata = read_json(MANIFEST)
    else:
        raise FileNotFoundError(metadata_path)

    if len(questions) != len(metadata):
        raise ValueError("QA and metadata must contain the same number of rows")
    if release:
        published = read_json(MANIFEST)
        if len(questions) != len(published):
            raise ValueError("The released split requires the full 2,946-row QA file")
        for idx, (item, meta, ref) in enumerate(zip(questions, metadata, published)):
            if (item["video"] != ref["concat_video"]
                    or question_digest(item) != ref["question_sha256"]
                    or meta.get("asked_segment_interval") != ref["asked_segment_interval"]
                    or meta.get("total_duration") != ref["total_duration"]):
                raise ValueError(f"QA or temporal annotation differs from release at row {idx}")

    indices = sorted(read_json(split_file)["splits"][split_name])
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(questions) for i in indices):
        raise ValueError(f"Invalid QA indices in {split_file} ({split_name})")
    for idx in indices:
        if (metadata[idx].get("qa_index") != idx
                or questions[idx]["video"] != metadata[idx].get("concat_video")):
            raise ValueError(f"QA and metadata are out of order at row {idx}")
    return questions, metadata, indices[:max_samples] if max_samples else indices


def use_local_window(start, end, duration, policy):
    """Validate an interval before constructing the Stage 2 video/audio inputs."""
    if start is None or end is None or not (math.isfinite(start) and math.isfinite(end)):
        return False
    if policy == "recorded":
        return end > start
    return math.isfinite(duration) and 0 <= start < end <= duration
