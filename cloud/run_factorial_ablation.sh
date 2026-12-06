#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

tag=factorial_ablation_20261123
logs="logs/$tag"
results="results/$tag"
runs="runs/$tag"
manifest=data/brain_mri_5domain/cases.jsonl
cache=caches/localizer_ablation_20261122/uniform_raw
config="experiments/$tag/no_modules.json"
mkdir -p "$logs" "$results" "$(dirname "$config")"
trap 'status=$?; printf "%s\n" "$status" > "$logs/exit.tmp"; mv "$logs/exit.tmp" "$logs/exit_code"' EXIT

python - <<'PY'
from pathlib import Path
from collections import Counter
import torch
from lesion_detector.io import sha256
from report_pipeline.data import read_json, write_json, load_report_cases
from report_pipeline.runner import decoder_identity

old = Path("runs/localizer_ablation_20261122")
uniform_cache = Path("caches/localizer_ablation_20261122/uniform_raw")
localized_cache = uniform_cache.with_name("localized_adm")
visual = Path("runs/semantic_ablation_20261122/visual_only/joint/best.pt")
records = load_report_cases("data/brain_mri_5domain/cases.jsonl")
assert Counter(row["split"] for row in records) == {"train": 702, "val": 94, "test": 199}
assert all((uniform_cache / (row["case_id"] + ".npz")).is_file() for row in records)
config = read_json("configs/report_biomistral_five_domain.json")
visual_only = {**config, "use_semantic": False}
for path, expected, cache in (
    (old / "uniform_raw/joint/best.pt", config, uniform_cache),
    (old / "localized_adm/joint/best.pt", config, localized_cache),
    (visual, visual_only, localized_cache),
):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["config"] == expected, str(path)
    assert state["cache_identity"] == sha256(cache / "identity.json"), str(path)
    assert state["decoder_identity"] == decoder_identity(expected), str(path)
write_json("experiments/factorial_ablation_20261123/no_modules.json", visual_only)
print("Validated previous checkpoints, image cache and data split.", flush=True)
PY

for stage in align joint; do
  out="$runs/$stage"
  if [[ -f "$out/status.json" ]]; then continue; fi
  args=()
  epochs=2
  if [[ "$stage" == joint ]]; then epochs=3; fi
  if [[ -f "$out/last.pt" ]]; then
    args=(--resume "$out/last.pt")
  elif [[ "$stage" == joint ]]; then
    args=(--initialize "$runs/align/best.pt")
  fi
  python -m report_pipeline train --cache-only-manifest --manifest "$manifest" \
    --config "$config" --cache "$cache" --output "$out" --stage "$stage" \
    --epochs "$epochs" --batch-size 1 --accumulation 16 "${args[@]}"
done

python -m report_pipeline generate --cache-only-manifest --manifest "$manifest" --split test \
  --checkpoint "$runs/joint/best.pt" --cache "$cache" \
  --output "$results/test_predictions.jsonl" --max-new-tokens 256 --resume
python -m report_pipeline evaluate --cache-only-manifest --manifest "$manifest" --split test \
  --predictions "$results/test_predictions.jsonl" --output "$results/test_metrics.json"
sha256sum "$runs/joint/best.pt" > "$results/checkpoint.sha256"

