#!/usr/bin/env bash
set -euo pipefail

export TRANSVIDEOBENCH_ROOT="${TRANSVIDEOBENCH_ROOT:-./trans_data_example}"

VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python run.py \
  --data "${1:-TransVideoBench_1fps}" \
  --model "${2:-Qwen3-VL-30B-A3B-Instruct}" \
  --verbose

# Usage:
#   bash run_trans_video_bench.sh
#   bash run_trans_video_bench.sh TransVideoBench_64frame Qwen3-VL-8B-Instruct
#
# You can also override the dataset root before running:
#   TRANSVIDEOBENCH_ROOT=/path/to/TransVideoBench bash run_trans_video_bench.sh
