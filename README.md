# FocusOmni: Coarse-to-Fine Temporal Evidence Grounding for Omni-Modal Video Reasoning

Code repository for FocusOmni, a video understanding framework that brings
explicit temporal evidence grounding into omni-modal reasoning, built on
[HumanOmniV2](https://github.com/JoeYing1019/HumanOmniV2) (Qwen2.5-Omni-7B).

- Paper: under review — the arXiv link and citation will be added upon publication.
- Model weights and ConcatBench videos will be released; the scripts in this
  repository document how they are produced.

## 👀 FocusOmni Overview

<p align="center">
    <img src="./assets/motivation.jpg" width="100%" height="100%">
</p>

Long videos often contain substantial content that is irrelevant to the
question. Existing omni-modal models reason directly over uniformly sampled
frames, so most of their visual and auditory context comes from distractor
segments, and the reasoning chain can be built on irrelevant evidence.
FocusOmni addresses this by making temporal grounding explicit: the model first
identifies the question-relevant temporal region, and only then concentrates
its visual and auditory processing inside that region before answering.

#### 🌟 Contributions in FocusOmni

1. We introduce explicit temporal evidence grounding into omni-modal video
   reasoning through a four-tag structured output (`segment` / `context` /
   `think` / `answer`). It extends HumanOmniV2's three-tag format with a
   segment prefix — the predicted time window in seconds — learned with LoRA
   SFT, so the model identifies the question-relevant temporal region before
   it reasons.

2. We propose a coarse-to-fine, two-stage pipeline. Stage 1 constructs a
   compact global temporal overview as a labeled K×K grid and predicts the
   evidence window; Stage 2 concentrates the frame budget inside that window
   through adaptive-rate dense sampling and crops the synchronized audio to
   the same interval.

3. We curate ConcatBench, a benchmark that concatenates question-relevant
   clips with distractor clips and derives segment annotations automatically,
   evaluating segment-level temporal evidence grounding under controlled
   temporal distraction.

<p align="center">
    <img src="./assets/method.jpg" width="100%" height="100%">
</p>

FocusOmni operates in two stages:

- **Stage 1 — coarse grounding (vision only).** The video timeline is projected
  onto a labeled K×K grid image (3×3 in our setup), so the model localizes the
  evidence by spatial position instead of reasoning over raw temporal order.
  Audio is not used for localization.
- **Stage 2 — fine-grained omni-modal reasoning.** The fixed frame budget is
  re-allocated inside the predicted window with an adaptive sampling rate:
  short windows are sampled densely and long windows sparsely, while the number
  of frames stays fixed. The audio track is cropped to the same interval,
  keeping visual and auditory evidence temporally aligned during reasoning.

## 📈 Main Results

<p align="center">
    <img src="./assets/teaser.jpg" width="85%" height="85%">
</p>

On the held-out test split of ConcatBench, FocusOmni reaches **52.4%** average
answer accuracy, outperforming open-source models of larger scale (e.g.,
InternVL3-14B and Gemma 3-27B) as well as the evaluated proprietary models,
while using a compact global overview plus a small set of localized frames.
Under a matched 8-frame budget, HumanOmniV2 reaches 44.6%; FocusOmni uses 8
adaptively sampled frames inside the predicted window plus the synchronized
audio segment. Transfer results on Daily-Omni and WorldSense are reported in
the paper.

## 🎯 Qualitative Comparison

<p align="center">
    <img src="./assets/comp.jpg" width="100%" height="100%">
</p>

Both models receive the same question and the same concatenated video. The
uniform-sampling baseline attends to irrelevant clips and predicts "Yes",
although the ground-truth answer is "No". FocusOmni first grounds the relevant
segment [65.0, 82.0] s, focuses its visual and auditory reasoning on the
localized evidence, and produces the correct answer "No".

## 📊 ConcatBench

<p align="center">
    <img src="./assets/concatbench_panels_pie.jpg" width="100%" height="100%">
</p>

Each ConcatBench video is built by concatenating a question-relevant clip with
one to four distractor clips, and the ground-truth segment — the boundary of
the asked clip — is derived automatically during splicing. Question-relevant
clips are drawn from IntentBench and Daily-Omni, while distractors come from
external datasets (e.g., EMER, Social-IQ) and mutual-interference clips sampled
from the benchmark collections themselves. The position of the relevant clip is
randomized and the total duration is capped at 150 seconds, so models cannot
rely on positional priors and must localize the evidence before answering. The
benchmark contains 1,000 concatenated videos and 2,946 QA pairs. The scripts in
`concat_dataset/` construct the videos and assemble four-tag (`segment` /
`context` / `think` / `answer`) supervision.

## 🖼 Case Study

<p align="center">
    <img src="./assets/case.jpg" width="100%" height="100%">
</p>

Stage 1 arranges the timeline into a labeled 3×3 grid and predicts the
question-relevant window. Stage 2 samples dense frames inside this window,
crops the audio to the same interval, and generates the four-tag response: the
segment field is emitted first, and the context, reasoning, and answer fields
refer to the localized clip.

## ⭐ Training and Evaluation

### Environment

Install the packages in `requirements.txt` together with the inference stack of
[HumanOmniV2](https://github.com/JoeYing1019/HumanOmniV2). The `run_*.sh` scripts
are SLURM templates — edit the paths at the top of each script before running:

```bash
#SBATCH -p gpu                                    # your partition
cd path/to/FocusOmni/training                 # your clone path
MODEL="path/to/HumanOmniV2"                       # base model
DATA="path/to/ConcatBench"                        # concatenated videos
export PYTHONPATH="path/to/HumanOmniV2-main/src/open-r1-multimodal/src:path/to/Ola:${PYTHONPATH}"
```

### Data preparation

```bash
# 1) build concatenated videos
#    asked clips from IntentBench (default: <data-root>/IntentBench) and Daily-Omni
#    distractor pool configured in concat_dataset/extra_datasets.yaml (e.g. EMER, Social-IQ)
python concat_dataset/concat.py \
    --data-root path/to/Data \
    --output-dir path/to/ConcatBench \
    --extra-config concat_dataset/extra_datasets.yaml \
    --dailyomni-qa path/to/Daily-Omni/qa.json

# 2) assemble four-tag targets: the segment field is inserted from the
#    automatically derived splicing annotations in meta.json, the context/think
#    content is generated by the model, and the answer is the original annotation
python concat_dataset/generate_4tag_data.py \
    --model-path path/to/HumanOmniV2 \
    --concat-dir path/to/ConcatBench \
    --output-dir path/to/ConcatBench

# 3) convert to SFT training data (segment + replay mix, train split only)
#    split_v2_70_10_20.json: 2056 train / 304 val / 586 test QA
cd training
python prepare_data.py \
    --input path/to/ConcatBench/qa_4tag.json \
    --meta path/to/ConcatBench/meta.json \
    --split_file ../concat_dataset/split_v2_70_10_20.json --split_name train \
    --output_dir ./data \
    --replay_ratio 0.4
```

### Training

```bash
cd training
bash run_lora_sft.sh
# LoRA rank 16, alpha 32 on q/k/v/o projections; LR 1e-5 with cosine decay
# and 5% warmup; 3000 steps; grad accum 8; full loss on the four-tag target.
# Full-modality SFT: 8 frames uniformly sampled over the full duration plus
# the audio track of the video.
```

In-training test evaluation is optional (`--test_eval_every`); it relies on a
separate `test_eval.py`, which is not included here — use the scripts in
`eval/` instead.

```bash
# merge the adapter and evaluate the merged model
python merge_lora.py --base_model path/to/HumanOmniV2 \
    --lora_path ./output/lora_segment/best --output path/to/FocusOmni
cd ../eval && sbatch run_all.sh
```

### Evaluation

```bash
# main benchmark: grid Stage-1 + dense Stage-2 + segment-cropped audio
cd eval
sbatch run_all.sh
```

`eval_concat.py` runs the full two-stage pipeline on ConcatBench and reports
answer accuracy together with segment IoU, while `eval_baselines.py` evaluates
external video models with uniform 8-frame sampling (video-only; omni-modal
baselines such as HumanOmniV2 additionally receive the audio track via
`--use_audio`) on the same benchmark. Both write their outputs as JSON next to
the scripts.
`eval_transfer.py` applies the same two-stage pipeline to the original
single-video benchmarks used in the transfer experiments (IntentBench,
WorldSense, Daily-Omni):

```bash
# transfer benchmark, e.g. WorldSense with a 3x3 grid and 8 dense frames
python eval/eval_transfer.py --model_path path/to/FocusOmni \
    --data_root path/to/WorldSense --data_format worldsense \
    --grid_size 3 --max_frames 8 --use_audio \
    --output ./results/worldsense_3x3_8f.json
```

The baseline comparisons in the paper use the same 8-frame protocol:

```bash
# proprietary models: direct provider endpoints (--model gpt4o / gemini / ...)
# or any OpenAI-compatible endpoint (--model gpt6sol / gemini4argon with
# --base_url and --model_id). Keys are read from environment variables.
export API_BASE_URL="https://your-endpoint/v1"
python eval/eval_api.py --model gpt6sol --model_id <model-id> \
    --data_root path/to/ConcatBench --output ./results/api_test.json

# open-weight baselines: Qwen3-VL / InternVL3 / Gemma 3 / HumanOmniV2
python eval/eval_open.py --model qwen3vl \
    --model_path path/to/Qwen3-VL-8B-Instruct \
    --data_root path/to/ConcatBench --n_frames 8 \
    --output ./results/qwen3vl_8f.json
```

`eval_api.py` and `eval_open.py` share the same question construction, frame
sampling, answer extraction, and scoring as the main evaluation, so all rows of
the comparison table are directly comparable. No credentials are stored in this
repository.

## 🗂 Repository structure

| Path | Contents |
| --- | --- |
| `concat_dataset/` | ConcatBench construction, four-tag data generation, and the 70/10/20 split |
| `training/` | LoRA SFT training, data preparation, and LoRA merge |
| `eval/` | ConcatBench main/transfer evaluation, proprietary-API and open-weight baselines |
| `assets/` | Figures used in this README |

### ✒️ Citation

The paper is under review. Citation information will be added upon publication.

## 👍 Acknowledgement

FocusOmni is built with reference to the following outstanding works:
[HumanOmniV2](https://github.com/JoeYing1019/HumanOmniV2),
[Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni), and many other awesome
models and datasets. Thanks!

## 📜 License

This project is released under the Apache License 2.0. See [LICENSE](./LICENSE).
