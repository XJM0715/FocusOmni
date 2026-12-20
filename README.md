# Question-Driven Temporal Perception for Long Video Understanding

Jisheng Dang, Junming Xu, Ronghao Lin, Bimei Wang, Jingwen Zhao, Wenjun Ma, Wei-Shi Zheng, Bin Hu, and Qi Tian

FocusOmni locates temporal evidence before answering questions about long videos. A grid LoRA adapter predicts an interval from a labeled visual overview. An answer LoRA adapter uses frames sampled inside that interval and audio cropped to the same boundaries. The adapters share a frozen HumanOmniV2 backbone based on Qwen2.5-Omni-7B. The response contains `<segment>`, `<context>`, `<think>`, and `<answer>`.

<p align="center"><img src="assets/method.jpg" width="95%" alt="FocusOmni inference pipeline"></p>

The backbone and processor are available from [HumanOmniV2](https://huggingface.co/PhilipC/HumanOmniV2).

## Results

| Paper experiment | Configuration | QA | Accuracy | Mean segment IoU |
| --- | --- | ---: | ---: | ---: |
| ConcatBench, Table I | Two adapters, 3×3 grid, 8 local frames, cropped audio, 896 | 586 | 57.7% | 0.690 |
| Daily-Omni, Table II | Single four-tag checkpoint, 3×3 grid, 16 local frames, 896 | 1,197 | 53.88% | |
| WorldSense, Table III | Single four-tag checkpoint, 3×3 grid, 8 local frames, 896 | 3,172 | 43.5% | |
| ConcatBench without grid, Table IV | Answer adapter, 8 uniform frames, 448 | 586 | 53.6% | 0.215 |
| ConcatBench without audio, Table IV | Two adapters, 3×3 grid, 8 local frames, 448 | 586 | 54.6% | 0.690 |

On the prescribed-window experiment, accuracy is **46.6%, 57.0%, 58.4%, and 56.6%** for target IoUs 0, 0.3, 0.6, and 0.9 on 502 paired questions, with Judge excluded. The [experiment provenance](results/README.md) records the sources, supported baseline commands and discrepancies with the paper.

[ConcatBench main comparison](assets/teaser.jpg) · [Benchmark composition](assets/concatbench_panels_pie.jpg)

## Environment

Use CUDA-enabled PyTorch and put FFmpeg/FFprobe on `PATH`. Run the commands from the repository root. The evaluation scripts load weights from local directories.

```bash
python -m pip install -r requirements.txt
```

Use a separate environment for baselines that require a different Transformers version. See the [baseline commands](results/README.md#baselines).

## ConcatBench data

ConcatBench combines clips from IntentBench and Daily-Omni with distractors, including clips from EMER and Social-IQ. It contains 1,000 videos and 2,946 questions. The [fixed split](concat_dataset/split_v2_70_10_20.json) has 2,056 train, 304 validation, and 586 test questions. It prevents relevant source clips from crossing the test/train-validation boundary. Some source clips appear as distractors on both sides.

For evaluation, place the ordered released `qa.json` (or `qa_4tag.json`) and `videos/` in your ConcatBench directory. The checked-in [temporal annotation manifest](concat_dataset/manifest.json) can substitute for `meta.json` for this dataset revision. Training requires the four-tag `qa_4tag.json`. The model weights and full benchmark video/QA bundle are separate from this repository.

To build from source videos, edit [the distractor configuration](concat_dataset/extra_datasets.yaml). A generated dataset can use the released split only if it matches the manifest. For a different build, use its corresponding split file.

```bash
python concat_dataset/concat.py --data-root /data/source --output-dir /data/ConcatBench \
  --extra-config concat_dataset/extra_datasets.yaml --dailyomni-qa /data/Daily-Omni/qa.json \
  --max-groups 1000 --max-total-duration 150 --seed 42
python concat_dataset/generate_4tag_data.py --model-path /models/HumanOmniV2 \
  --concat-dir /data/ConcatBench --output-dir /data/ConcatBench
```

The local generator uses the annotated answer and time range in the prompt. It uses frames sampled across the concatenated video and includes its soundtrack when available. This produces new context and explanation targets while copying the segment and answer labels from the dataset. Use the original training targets to reproduce the archived run.

### Optional Gemini API data generation

With `google-genai` installed and `GEMINI_API_KEY` set, this optional script uploads the annotated clip with its audio and asks Gemini for observations and a short explanation. It copies the temporal interval and answer from the dataset. The model ID is configurable. This is an alternative generator for new training annotations.

```bash
python -m pip install google-genai
python concat_dataset/generate_4tag_data_api.py --model "$GEMINI_MODEL" \
  --concat-dir /data/ConcatBench --output-dir output/gemini --max-samples 5
```

Review `qa_4tag.preview.json`, then remove `--max-samples` to generate all train rows. With the same output directory and model, generation resumes from its checkpoint. The final `qa_4tag.json` keeps the original QA order and carries through the validation and test rows so split indices stay valid. To use it for training, place it in the ConcatBench directory alongside the matching `meta.json` and `videos/`.

## Train the two adapters

```bash
python training/run_sft.py --base_model /models/HumanOmniV2 \
  --data_root /data/ConcatBench --output_dir output/focusomni
```

The answer adapter trains for 2,000 steps at resolution 448 on eight uniformly sampled frames with audio when available, four-tag supervision, and three-tag replay. It uses cosine decay with 5% warmup and selects its checkpoint by loss on a subset of the training data. The grid adapter trains independently for 1,200 steps on 3×3 grid-to-segment examples. Both use rank 16, alpha 32, a learning rate of 1e-5, batch size 1 and gradient accumulation 8. The launcher also accepts `--stage answer` and `--stage grid`.

## Evaluate ConcatBench

```bash
python eval/eval_concat.py --base_model /models/HumanOmniV2 \
  --grid_adapter output/focusomni/grid/final --answer_adapter output/focusomni/answer/best \
  --data_root /data/ConcatBench --grid_size 3 --max_frames 8 --resolution 896 \
  --use_audio --output results/concat_896.json
```

The evaluator defaults to the fixed test split and the window policy used by the archived 57.7% run. The optional `--window_policy strict` applies full-video fallback to predictions outside the video duration.

## Ablations and controlled localization

```bash
python eval/eval_ablation.py --variant no_grid --base_model /models/HumanOmniV2 \
  --grid_adapter output/focusomni/grid/final --answer_adapter output/focusomni/answer/best \
  --data_root /data/ConcatBench --resolution 448 --window_policy recorded \
  --output results/no_grid_448.json
python eval/eval_controlled.py --base_model /models/HumanOmniV2 \
  --answer_adapter output/focusomni/answer/best --data_root /data/ConcatBench \
  --max_frames 8 --resolution 448 --output results/controlled_448.json
```

Other ablation variants are `full`, `no_audio`, `grid2`, `grid4`, and `grid5`. Each grid variant uses the same adapter trained at K=3. The controlled experiment uses shifted windows with the same duration as the annotated clip.

The ConcatBench evaluations above can also be run as a suite from Bash with `bash eval/run_all.sh BASE_MODEL GRID_ADAPTER ANSWER_ADAPTER CONCATBENCH`.

## Transfer to Daily-Omni and WorldSense

Use the original, non-concatenated datasets. Tables II and III match archived runs of the single four-tag checkpoint.

```bash
python eval/eval_transfer_single.py --model_path /models/HumanOmniV2_4tag \
  --data_format dailyomni --data_root /data/Daily-Omni --grid_size 3 \
  --max_frames 16 --resolution 896 --use_audio --output results/dailyomni.json
```

For WorldSense, pass `--data_format worldsense --data_root /data/WorldSense --max_frames 8`. The [two-adapter transfer script](eval/eval_transfer.py) implements the later transfer configuration and supports a dataset check with `--dry_run`.

## Archived results

[Archived per-question results](results/reference) include answer scores, temporal intervals, and run metadata. See the [experiment provenance](results/README.md) for the data behind the tables and figures, the [worked example](assets/case.jpg), and the [comparison with uniform sampling](assets/comp.jpg).

## Citation

```bibtex
@unpublished{dang2026focusomni,
  title  = {Question-Driven Temporal Perception for Long Video Understanding},
  author = {Dang, Jisheng and Xu, Junming and Lin, Ronghao and Wang, Bimei
            and Zhao, Jingwen and Ma, Wenjun and Zheng, Wei-Shi and Hu, Bin and Tian, Qi},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

The FocusOmni code is distributed under [Apache 2.0](LICENSE). Source benchmark data and model weights retain their respective terms.
