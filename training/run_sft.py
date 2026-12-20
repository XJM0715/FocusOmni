"""Prepare the released train split and train the two FocusOmni adapters."""

import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "eval"))
from bench import DEFAULT_SPLIT, MANIFEST, load_concat


def launch(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--output_dir", default=Path("output/focusomni"), type=Path)
    parser.add_argument("--stage", choices=("both", "answer", "grid"), default="both")
    parser.add_argument("--split_file", default=DEFAULT_SPLIT, type=Path)
    args = parser.parse_args()

    qa = args.data_root / "qa_4tag.json"
    if not qa.is_file():
        parser.error(f"Training requires {qa}")
    load_concat(args.data_root, args.split_file, "train")
    meta = args.data_root / "meta.json"
    if not meta.is_file():
        meta = MANIFEST

    data = args.output_dir / "data"
    stages = ("answer", "grid") if args.stage == "both" else (args.stage,)
    for stage in stages:
        target = args.output_dir / stage
        if target.exists() and any(target.iterdir()):
            parser.error(f"Use an empty checkpoint directory for {stage}: {target}")

    launch("prepare_data.py", "--input", qa, "--meta", meta,
           "--split_file", args.split_file, "--split_name", "train",
           "--output_dir", data, "--replay_ratio", 0.4)
    common = [
        "--model_path", args.base_model, "--video_root", args.data_root,
        "--segment_data_path", data / "segment_train.json",
        "--replay_data_path", data / "replay_train.json",
        "--video_resolution", 448, "--max_video_frames", 8,
        "--batch_size", 1, "--gradient_accumulation_steps", 8,
        "--learning_rate", 1e-5, "--lora_rank", 16, "--lora_alpha", 32,
        "--log_every", 10, "--num_workers", 1, "--seed", 42,
    ]
    if "answer" in stages:
        launch("train_lora_sft.py", *common, "--output_dir", args.output_dir / "answer",
               "--max_steps", 2000, "--checkpoint_every", 500, "--eval_steps", 100,
               "--replay_ratio", 0.4, "--worker_restart_every", 200)
    if "grid" in stages:
        launch("train_grid.py", *common, "--output_dir", args.output_dir / "grid",
               "--grid_cache", args.output_dir / "grid_cache", "--max_steps", 1200,
               "--K", 3, "--cell_size", 340, "--checkpoint_every", 200,
               "--new_adapter", "--grid_only")


if __name__ == "__main__":
    main()
