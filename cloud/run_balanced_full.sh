#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

tag=balanced_full_20261121
output=results/$tag
mkdir -p "$output" logs
trap 'printf "%s\n" "$?" > "$output/exit.txt"' EXIT
manifest=data/brain_mri_3domain/cases.jsonl
cache=caches/mri_3domain
run=runs/$tag

python -m unittest discover -s tests -v
python - <<'PY'
from transformers import AutoTokenizer
from report_pipeline.data import load_cases, impression_token_start

tokenizer = AutoTokenizer.from_pretrained("weights/biomistral", local_files_only=True)
rows = [x for x in load_cases("data/brain_mri_3domain/cases.jsonl") if x["split"] in ("train", "val")]
for row in rows:
    report = row["report"]
    target = tokenizer.encode(report, add_special_tokens=False)[:383] + [tokenizer.eos_token_id]
    try:
        impression_token_start(tokenizer, report, target)
    except ValueError as exc:
        raise ValueError(f"{row['case_id']}: {exc}") from exc
print(f"Verified target tokenization and section boundaries for {len(rows)} reports", flush=True)
PY

if [[ ! -f "$run/status.json" ]]; then
    if [[ -f "$run/last.pt" ]]; then
        start=(--resume "$run/last.pt")
    else
        start=(--initialize runs/mri_align/best.pt)
    fi
    python -m report_pipeline train --manifest "$manifest" --config configs/report_biomistral_balanced_full.json \
        --cache "$cache" --stage joint --epochs 3 --batch-size 1 --accumulation 16 \
        --output "$run" --device cuda:0 "${start[@]}"
fi
python -m report_pipeline generate --manifest "$manifest" --split test --cache "$cache" \
    --checkpoint "$run/best.pt" --max-new-tokens 256 --output "$output/predictions.jsonl" \
    --device cuda:0 --resume
python -m report_pipeline evaluate --manifest "$manifest" --split test \
    --predictions "$output/predictions.jsonl" --output "$output/metrics.json"
python -m tools.compare_report_sections --manifest "$manifest" --baseline results/mri_test_predictions.jsonl \
    --sectioned "$output/predictions.jsonl" --output "$output/section_comparison.json"
