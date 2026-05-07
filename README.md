# VLMEvalKit MetroSurv

This repository is a submission-ready, desensitized evaluation package for `TransVideoBench`. It keeps the benchmark implementation and runtime entrypoints needed for evaluation, while removing unrelated writing projects, historical outputs, internal paths, and git metadata.

## What Is Included

- `vlmeval/dataset/transvideobench.py`: dataset loading, prompt construction, and metric computation.
- `vlmeval/dataset/video_dataset_config.py`: sampling presets such as `TransVideoBench_64frame` and `TransVideoBench_1fps`.
- `vlmeval/config.py`: model registry. Internal local checkpoint paths have been replaced by public model ids or environment-variable overrides.
- `run.py` and `run_trans_video_bench.sh`: evaluation entrypoints.
- `trans_data_example/`: a minimal public example showing the expected annotation format.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

## Supported Evaluation Presets

`TransVideoBench` supports mixed-task evaluation over:

- `mcq`: single-video multiple choice
- `tg`: single-video temporal grounding
- `mv`: two-video multi-view multiple choice

The commonly used presets are:

- `TransVideoBench_64frame`
- `TransVideoBench_50frame`
- `TransVideoBench_24frame`
- `TransVideoBench_1fps`
- `TransVideoBench_2fps`
- `TransVideoBench_MCQ_64frame`
- `TransVideoBench_MCQ_1fps`
- `TransVideoBench_TG_64frame`
- `TransVideoBench_TG_1fps`
- `TransVideoBench_TG_2fps`
- `TransVideoBench_MV_64frame`

## Dataset Layout

Set `TRANSVIDEOBENCH_ROOT` to your dataset root, or place a small example under `./trans_data_example`.

Expected annotation files:

- `results-en_en.merged.json` for MCQ
- `results-tg-en_en.merged.json` for TG
- `results-mv-en_en.json` for MV

You can override those names with environment variables if your release package uses different filenames.

Example layout:

```text
TransVideoBench/
|-- results-en_en.merged.json
|-- results-tg-en_en.merged.json
|-- results-mv-en_en.json
|-- videos-mask/
|   `-- 1.mp4
|-- videos-tg-mask/
|   `-- 101.mp4
`-- videos-mv-mask/
    |-- 201-upstream.mp4
    `-- 201-downstream.mp4
```

The loader also accepts release-friendly relative paths inside JSON annotations, for example:

- MCQ/TG: `video` or `video_path`
- MV: `upstream_video` and `downstream_video`

If explicit paths are absent, the loader falls back to sample-id-based filenames such as `videos-mask/<id>.mp4`, `videos-tg-mask/<id>.mp4`, or `videos-mv-mask/<id>-upstream.mp4`.

## Environment Variables

Dataset configuration:

```bash
export TRANSVIDEOBENCH_ROOT=/path/to/TransVideoBench
export TRANSVIDEOBENCH_MCQ_FILE=results-en_en.merged.json
export TRANSVIDEOBENCH_TG_FILE=results-tg-en_en.merged.json
export TRANSVIDEOBENCH_MV_FILE=results-mv-en_en.json
export TRANSVIDEOBENCH_MCQ_VIDEO_DIR=videos-mask
export TRANSVIDEOBENCH_TG_VIDEO_DIR=videos-tg-mask
export TRANSVIDEOBENCH_MV_VIDEO_DIR=videos-mv-mask
export TRANSVIDEOBENCH_ENABLE_FRAME_TIMESTAMPS=false
```

Optional model overrides in `vlmeval/config.py`:

```bash
export QWEN3_VL_30B_A3B_INSTRUCT_MODEL_PATH=/path/to/local/checkpoint
export TIMELENS_8B_MODEL_PATH=/path/to/local/checkpoint
export INTERNVL3_5_38B_MODEL_PATH=/path/to/local/checkpoint
```

If these variables are unset, the code falls back to public model ids where possible.

## Run Evaluation

Run the provided wrapper:

```bash
bash run_trans_video_bench.sh
```

Or specify preset and model explicitly:

```bash
bash run_trans_video_bench.sh TransVideoBench_64frame Qwen3-VL-8B-Instruct
```

Equivalent direct command:

```bash
TRANSVIDEOBENCH_ROOT=/path/to/TransVideoBench \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
python run.py --data TransVideoBench_1fps --model Qwen3-VL-30B-A3B-Instruct --verbose
```

## Metrics

- `mcq` and `mv` are scored by answer matching over options `A/B/C/D`.
- `tg` is scored with temporal IoU and reports `mIoU`, `R@0.3`, `R@0.5`, and `R@0.7`.
- The summary report includes overall results and stratified breakdowns such as `static_dynamic`, `category`, and `duration_bucket`.

## Minimal Public Example

`trans_data_example/` is intentionally tiny and only documents the expected input format. It does not include the full benchmark and does not ship historical evaluation outputs.
