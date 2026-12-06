#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

tag=section_ablation_20261121
mkdir -p "results/$tag" logs
trap 'printf "%s\n" "$?" > "results/$tag/exit.txt"' EXIT
manifest=data/brain_mri_3domain/cases.jsonl
cache=caches/mri_3domain
run=runs/$tag

python -m unittest discover -s tests -v
while pgrep -f '^python -m tools.section_evidence_audit ' >/dev/null; do sleep 3; done

if [[ ! -f "$run/status.json" ]]; then
    if [[ -f "$run/last.pt" ]]; then
        start=(--resume "$run/last.pt")
    else
        start=(--initialize runs/mri_align/best.pt)
    fi
    python -m report_pipeline train --manifest "$manifest" --config configs/report_biomistral_sectioned.json \
        --cache "$cache" --stage joint --epochs 3 --batch-size 1 --accumulation 16 \
        --output "$run" --device cuda:0 "${start[@]}"
fi

python -m report_pipeline generate --manifest "$manifest" --split test --cache "$cache" \
    --checkpoint "$run/best.pt" --max-new-tokens 256 --output "results/$tag/predictions.jsonl" \
    --device cuda:0 --resume
python -m report_pipeline evaluate --manifest "$manifest" --split test \
    --predictions "results/$tag/predictions.jsonl" --output "results/$tag/metrics.json"
python -m tools.compare_report_sections --manifest "$manifest" --baseline results/mri_test_predictions.jsonl \
    --sectioned "results/$tag/predictions.jsonl" --output "results/$tag/section_comparison.json"
