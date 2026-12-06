#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

node=/root/autodl-tmp
logs=$node/medrrg_logs
trap 'printf "%s\n" "$?" > "$logs/domain_pilot.exit"' EXIT
until [[ -f "$logs/encoders.ready" && -f "$logs/pilot_data.ready" ]]; do sleep 3; done
cd "$node/MedRRG_Cloud"
cp "$logs/domain_report_pilot.py" tools/domain_report_pilot.py
cache=caches/domain_pilot_20261121
output=results/domain_pilot_20261121
if [[ ! -f "$logs/domain_pilot_cache.ready" ]]; then
    python -m tools.domain_report_pilot cache --cache "$cache"
    touch "$logs/domain_pilot_cache.ready"
fi
until [[ -f "$logs/weights.ready" ]]; do sleep 3; done
python -m tools.domain_report_pilot generate --cache "$cache" --output "$output"
