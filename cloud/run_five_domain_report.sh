#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

tag=five_domain_20261121
node=/root/autodl-tmp
logs=$node/medrrg_logs
uploads=$node/five_domain_upload
train_output=runs/$tag
results=results/$tag
manifest=data/brain_mri_5domain/cases.jsonl
config=configs/report_biomistral_five_domain.json
cache=caches/mri_5domain
parent=weights/domain_pilot/decoder_adapter.pt
mkdir -p "$logs" "$results"
trap 'printf "%s\n" "$?" > "$logs/$tag.exit"' EXIT

until [[ -f "$uploads/new-domain.ready" ]]; do sleep 3; done
if [[ ! -f "$logs/$tag.new_cache_ready" ]]; then
    python -m tools.cache_five_domain_report --localizer-batch 16
    touch "$logs/$tag.new_cache_ready"
fi

echo "Waiting for verified three-domain evidence"
until [[ -f "$uploads/parent-cache.ready" ]]; do sleep 5; done
if [[ ! -f "$cache/identity.json" ]]; then
    python -m tools.cache_five_domain_report --merge --parent-adapter "$parent"
fi

python - <<'PY'
from pathlib import Path
from report_pipeline.data import read_json, write_json

source = read_json(Path("configs/report_biomistral_cloud.json"))
write_json(Path("configs/report_biomistral_five_domain.json"), {**source, "position_dim": 10})
PY

if [[ ! -f "$train_output/status.json" ]]; then
    if [[ -f "$train_output/last.pt" ]]; then
        init=(--resume "$train_output/last.pt")
    else
        init=(--initialize "$parent")
    fi
    python -m report_pipeline train --cache-only-manifest --manifest "$manifest" \
        --config "$config" --cache "$cache" --output "$train_output" --stage joint \
        --epochs 3 --batch-size 1 --accumulation 16 "${init[@]}"
fi
python -m report_pipeline generate --cache-only-manifest --manifest "$manifest" \
    --cache "$cache" --split test --checkpoint "$train_output/best.pt" --max-new-tokens 256 \
    --output "$results/test_predictions.jsonl" --resume
python -m report_pipeline evaluate --cache-only-manifest --manifest "$manifest" \
    --split test --predictions "$results/test_predictions.jsonl" --output "$results/test_metrics.json"
