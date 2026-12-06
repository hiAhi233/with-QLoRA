#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

node=/root/autodl-tmp
logs=$node/medrrg_logs
uploads=$node/five_domain_upload
trap 'printf "%s\n" "$?" > "$logs/five_domain_parent.exit"' EXIT

while [[ ! -f "$logs/five_domain_20261121.new_cache_ready" ]]; do
    if [[ -f "$logs/five_domain_20261121.exit" ]] && [[ $(cat "$logs/five_domain_20261121.exit") != 0 ]]; then
        echo "New-domain evidence failed"
        exit 1
    fi
    sleep 5
done
python -m tools.rebuild_parent_report_evidence select --localizer-batch 24
touch "$uploads/parent-selection.ready"

until [[ -f "$uploads/parent-slices.ready" ]]; do sleep 5; done
python -m tools.rebuild_parent_report_evidence encode --archive "$uploads/parent_slices.tar"
touch "$uploads/parent-cache.ready"
