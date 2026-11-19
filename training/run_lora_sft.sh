#!/bin/bash
# ===========================================================================
# LoRA SFT: learn <segment> prefix for HumanOmniV2
# Strategy: freeze base, LoRA on q/k/v/o_proj, full loss on the 4-tag target
# Recipe: full-modality SFT (8 uniformly sampled frames + audio), train split
# only (70/10/20 split), 3000 steps.
# ===========================================================================
set -e

# ── Paths (adjust to your server) ──────────────────────────────────────
MODEL_PATH="path/to/HumanOmniV2"
PROCESSOR_PATH="path/to/HumanOmniV2"
SRC_DIR="path/to/HumanOmniV2-main/src/open-r1-multimodal"
VIDEO_ROOT="path/to/ConcatBench"
QA_4TAG="/path/to/qa_4tag.json"                      # <-- ADJUST
META_JSON="${VIDEO_ROOT}/meta.json"                 # <-- ADJUST if needed
SPLIT_FILE="../concat_dataset/split_v2_70_10_20.json"
OUTPUT_DIR="./output/lora_segment"
DATA_DIR="./data"

# ── Environment ────────────────────────────────────────────────────────
cd "$(dirname "$0")"                          # run from training/
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="${SRC_DIR}/src:${PYTHONPATH}"
export PYTHONWARNINGS="ignore"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Single GPU: do NOT export RANK/LOCAL_RANK/WORLD_SIZE
# Multi-GPU: use torchrun which sets these automatically

# ── Step 1: Prepare data (if not already done) ─────────────────────────
if [ ! -f "${DATA_DIR}/segment_train.json" ]; then
    echo "=== Preparing training data ==="
    python prepare_data.py \
        --input "${QA_4TAG}" \
        --meta "${META_JSON}" \
        --split_file "${SPLIT_FILE}" --split_name train \
        --output_dir "${DATA_DIR}" \
        --replay_ratio 0.4
fi

# ── Step 2: Train ──────────────────────────────────────────────────────
echo "=== Starting LoRA SFT training ==="
mkdir -p "${OUTPUT_DIR}"

python train_lora_sft.py \
    --model_path "${MODEL_PATH}" \
    --processor_path "${PROCESSOR_PATH}" \
    --segment_data_path "${DATA_DIR}/segment_train.json" \
    --replay_data_path "${DATA_DIR}/replay_train.json" \
    --video_root "${VIDEO_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --max_steps 3000 \
    --replay_ratio 0.4 \
    --lora_rank 16 \
    --lora_alpha 32 \
    --max_video_frames 8 \
    --video_fps 0.5 \
    --checkpoint_every 500 \
    --eval_steps 100 \
    --log_every 10 \
    --seed 42 \
    2>&1 | tee "${OUTPUT_DIR}/train.log"

echo "=== Done ==="
echo "LoRA weights saved to ${OUTPUT_DIR}/final/"
echo "To load: PeftModel.from_pretrained(base_model, '${OUTPUT_DIR}/final')"

# ── Multi-GPU alternative (replace Step 2 above) ───────────────────────
# torchrun --nproc_per_node=8 train_lora_sft.py \
#     --model_path "${MODEL_PATH}" \
#     --processor_path "${PROCESSOR_PATH}" \
#     --segment_data_path "${DATA_DIR}/segment_train.json" \
#     --replay_data_path "${DATA_DIR}/replay_train.json" \
#     --video_root "${VIDEO_ROOT}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --batch_size 1 --gradient_accumulation_steps 1 \
#     --learning_rate 1e-5 --max_steps 3000 \
#     --max_video_frames 8 --video_fps 0.5 \
#     --lora_rank 16 --lora_alpha 32 \
#     --checkpoint_every 500 --log_every 10 \
#     2>&1 | tee "${OUTPUT_DIR}/train.log"
