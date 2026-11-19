#!/bin/bash
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o foc_cat_%j.out
#SBATCH -e foc_cat_%j.err
#SBATCH -J foc_cat

cd path/to/FocusOmni/eval

PY=path/to/envs/focusomni_env/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONWARNINGS="ignore"

MODEL_BASE="path/to/HumanOmniV2"
MODEL_FOC="path/to/FocusOmni"
DATA="path/to/ConcatBench"
mkdir -p results

# ============================
# FocusOmni: 3x3 grid Stage-1 + 8 adaptive frames + segment-cropped audio
# ============================
srun "${PY}" eval_concat.py \
    --model_path "${MODEL_FOC}" --data_root "${DATA}" \
    --grid_size 3 --max_frames 8 --resolution 896 --use_audio \
    --output ./results/concat_focusomni_3x3_8f_audio.json

# ============================
# HumanOmniV2 baseline: 8 uniformly sampled frames + full audio track
# (omni-modal backbone baseline; the no-grid path keeps only the answer)
# ============================
srun "${PY}" eval_concat.py \
    --model_path "${MODEL_BASE}" --data_root "${DATA}" \
    --no_grid --max_frames 8 --resolution 896 --use_audio \
    --output ./results/concat_humanomniv2_8f_audio.json

echo "==== ConcatBench done ===="
