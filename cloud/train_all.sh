#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUTF8=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p logs runs results caches

CONFIG=configs/report_biomistral_cloud.json
CACHE=caches/mri_3domain

python -m tools.verify_cloud_bundle --fast 2>&1 | tee logs/10_verify_before_training.log

python -m report_pipeline cache \
  --manifest data/brain_mri_3domain/cases.jsonl \
  --config configs/evidence_mri_triple.json \
  --output "$CACHE" --device cuda:0 2>&1 | tee logs/11_cache_all.log

run_stage() {
  local stage="$1"
  local manifest="$2"
  local epochs="$3"
  local output="$4"
  local initialize="${5:-}"
  local cache="${6:-}"
  if [[ -f "$output/status.json" ]]; then
    echo "Skipping completed stage: $stage"
    return
  fi
  local args=(python -m report_pipeline train --manifest "$manifest" --config "$CONFIG"
              --stage "$stage" --epochs "$epochs" --batch-size 1 --accumulation 16
              --output "$output" --device cuda:0)
  if [[ -n "$cache" ]]; then args+=(--cache "$cache"); fi
  if [[ -f "$output/last.pt" ]]; then
    args+=(--resume "$output/last.pt")
  elif [[ -n "$initialize" ]]; then
    args+=(--initialize "$initialize")
  fi
  "${args[@]}" 2>&1 | tee "logs/20_${stage}.log"
}

run_stage language data/report_text_5domain/cases.jsonl 1 runs/language_warmup
run_stage align data/brain_mri_3domain/cases.jsonl 2 runs/mri_align runs/language_warmup/best.pt "$CACHE"
run_stage joint data/brain_mri_3domain/cases.jsonl 3 runs/mri_joint runs/mri_align/best.pt "$CACHE"

python -m report_pipeline generate \
  --manifest data/brain_mri_3domain/cases.jsonl --split test \
  --cache "$CACHE" --checkpoint runs/mri_joint/best.pt \
  --max-new-tokens 256 --output results/mri_test_predictions.jsonl \
  --device cuda:0 --resume 2>&1 | tee logs/30_generate.log

python -m report_pipeline evaluate \
  --manifest data/brain_mri_3domain/cases.jsonl --split test \
  --predictions results/mri_test_predictions.jsonl \
  --output results/mri_test_metrics.json 2>&1 | tee logs/31_evaluate.log

echo "Training and test generation completed."
