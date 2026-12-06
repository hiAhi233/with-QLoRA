#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
tag=report_data_efficiency_20261124
mkdir -p "logs/$tag"
trap 'status=$?; printf "%s\n" "$status" > "logs/$tag/exit.tmp"; mv "logs/$tag/exit.tmp" "logs/$tag/exit_code"' EXIT
python -m tools.report_data_efficiency run

