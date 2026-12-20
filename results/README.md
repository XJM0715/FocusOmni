# Experiment provenance

[`reference/`](reference) contains archived per-question scores, temporal intervals and run metadata. The files omit raw generations and absolute video paths.

| Paper item | Reference files |
| --- | --- |
| Table I and Fig. 8 | `concat_896.json`, two adapters, 586 QA |
| Tables II and III | `dailyomni_single_896.json` and `worldsense_single_896.json`, single four-tag checkpoint |
| Table IV | `no_grid_448.json` and `no_audio_448.json`, 586 QA each |
| Fig. 6a | `grid2_448.json`, `concat_448.json`, `grid4_448.json`, and `grid5_448.json` |
| Fig. 6b, Fig. 9 and Table V | `controlled_448.json`; Fig. 6b uses the questions available per target and Fig. 9 uses the 502-question intersection |
| Later two-adapter transfer | `dailyomni_dual_448.json` (48.24%, 1,196 QA) and `worldsense_dual_448.json` (39.92%, 3,171 QA) |

The complete reference run is `concat_896.json` (338/586, mIoU 0.6902). The archived K=3 grid-size point comes from `concat_448.json` (337/585, mIoU 0.6912). Table IV labels its complete-model row as 448 and prints 57.7% and 69.0%, which match the complete 896 archive.

The 896 archive reports zero full-video fallbacks and includes 69 predicted ends beyond the duration in the metadata. The evaluation CLI defaults to the archived acceptance rule. The optional strict mode applies the boundary checks described in the manuscript.

The Fig. 7 illustration reports [85.0, 150.0] s. The archived 896 run for the same question (QA 2522) predicted [89.2, 149.3] s and also answered A. The figure is included as the paper illustration.

## Baselines

The scripts use the fixed ConcatBench test split by default. Use the model-specific environment for Qwen3-VL or Ola and the appropriate client SDK for hosted models. Use VideoLLaMA2's native video pipeline for its baseline.

```bash
python eval/eval_open.py --model qwen3vl --model_path /models/Qwen3-VL \
  --data_root /data/ConcatBench --n_frames 8 --output results/qwen3vl.json
python eval/eval_av_baselines.py --model_name Qwen2.5-Omni --model_path /models/Qwen2.5-Omni-7B \
  --data_root /data/ConcatBench --max_frames 8 --use_audio --output results/qwen25omni.json
python eval/eval_ola.py --model_path /models/Ola-7B --data_root /data/ConcatBench \
  --n_frames 8 --output results/ola.json
python eval/eval_api.py --model gpt6sol --model_id gpt-5.6-sol \
  --data_root /data/ConcatBench --video_mode frames --n_frames 8 --max_output_tokens 1024 \
  --output results/gpt56sol.json
```

For the relay example, set `API_BASE_URL` and `GPT6_API_KEY` in the shell. The backend alias and provider model ID are separate arguments.

`reference/baselines/` includes GPT-5.6-Sol, Gemini-3.1-Flash-Lite, Gemini-3-Flash and Gemma-3-27B results consistent with Table I rounding. The available InternVL3 and Qwen3-VL files are included at 47.27% and 42.66%. Table I prints 47.4% and 42.3%, respectively. The local Ola result used 64 frames. The JSON bundle covers the archived files available for this repository update.
