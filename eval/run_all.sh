#!/usr/bin/env bash
# Usage: bash eval/run_all.sh BASE_MODEL GRID_ADAPTER ANSWER_ADAPTER CONCATBENCH [OUTPUT_DIR]
set -euo pipefail
if (( $# < 4 || $# > 5 )); then
  echo "Usage: $0 BASE_MODEL GRID_ADAPTER ANSWER_ADAPTER CONCATBENCH [OUTPUT_DIR]" >&2
  exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON:-python}"
base_model="$1"
grid_adapter="$2"
answer_adapter="$3"
data="$4"
output="${5:-results}"
mkdir -p "$output"

"$python_bin" "$script_dir/eval_concat.py" \
  --base_model "$base_model" --grid_adapter "$grid_adapter" --answer_adapter "$answer_adapter" \
  --data_root "$data" --split_name test --grid_size 3 --max_frames 8 --resolution 896 \
  --use_audio --output "$output/concat_896.json"

for variant in full no_grid no_audio grid2 grid4 grid5; do
  "$python_bin" "$script_dir/eval_ablation.py" \
    --variant "$variant" --base_model "$base_model" --grid_adapter "$grid_adapter" \
    --answer_adapter "$answer_adapter" --data_root "$data" --split_name test \
    --max_frames 8 --resolution 448 --output "$output/${variant}_448.json"
done

"$python_bin" "$script_dir/eval_controlled.py" \
  --base_model "$base_model" --answer_adapter "$answer_adapter" --data_root "$data" \
  --split_name test --max_frames 8 --resolution 448 --output "$output/controlled_448.json"
