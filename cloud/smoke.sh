#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONUTF8=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p logs
python -m report_pipeline cache \
  --manifest data/brain_mri_3domain/cases.jsonl \
  --config configs/evidence_mri_triple.json \
  --output caches/cloud_smoke \
  --device cuda:0 --limit 1 2>&1 | tee logs/00_cache_smoke.log

CASE_ID=$(python -c 'import json; print(json.loads(open("data/brain_mri_3domain/cases.jsonl", encoding="utf-8").readline())["case_id"])')
python -m tools.smoke_biomistral \
  --config configs/report_biomistral_cloud.json \
  --cache caches/cloud_smoke \
  --case-id "$CASE_ID" \
  --device cuda:0 2>&1 | tee logs/01_biomistral_smoke.log
