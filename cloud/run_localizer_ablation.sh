#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
tag=localizer_ablation_20261122
mkdir -p "logs/$tag" "results/$tag"
trap 'printf "%s\n" "$?" > "logs/$tag/exit_code"' EXIT
manifest=data/brain_mri_5domain/cases.jsonl
config=configs/report_biomistral_five_domain.json
until [[ -f "experiments/$tag/parent.ready" ]]; do sleep 3; done
mkdir -p "caches/$tag/localized_adm"
cp -al caches/mri_5domain/. "caches/$tag/localized_adm/"
for branch in localized_adm uniform_raw localized_raw; do
  if [[ "$branch" == uniform_raw ]]; then
    until [[ -f "experiments/$tag/inputs.ready" ]]; do sleep 3; done
    python -m tools.localizer_report_ablation cache
  fi
  cache="caches/$tag/$branch"
  for stage in align joint; do
    out="runs/$tag/$branch/$stage"
    if [[ -f "$out/status.json" ]]; then continue; fi
    args=()
    if [[ -f "$out/last.pt" ]]; then
      args=(--resume "$out/last.pt")
    elif [[ "$stage" == joint ]]; then
      args=(--initialize "runs/$tag/$branch/align/best.pt")
    fi
    epochs=2
    if [[ "$stage" == joint ]]; then epochs=3; fi
    python -m report_pipeline train --cache-only-manifest --manifest "$manifest" \
      --config "$config" --cache "$cache" --output "$out" --stage "$stage" \
      --epochs "$epochs" --batch-size 1 --accumulation 16 "${args[@]}" \
      2>&1 | tee "logs/$tag/${branch}_${stage}.log"
  done
  python -m report_pipeline generate --cache-only-manifest --manifest "$manifest" --split test \
    --checkpoint "runs/$tag/$branch/joint/best.pt" --cache "$cache" \
    --output "results/$tag/$branch/test_predictions.jsonl" --max-new-tokens 256 --resume \
    2>&1 | tee "logs/$tag/${branch}_generate.log"
  python -m report_pipeline evaluate --cache-only-manifest --manifest "$manifest" --split test \
    --predictions "results/$tag/$branch/test_predictions.jsonl" \
    --output "results/$tag/$branch/test_metrics.json"
done
python -m tools.localizer_report_ablation summarize
