#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

logs=/root/autodl-tmp/medrrg_logs
trap 'printf "%s\n" "$?" > "$logs/five_domain_unadapted.exit"' EXIT
python - <<'PY'
import torch

from lesion_detector.io import save_checkpoint, sha256
from report_pipeline.data import load_report_cases, local_path, write_json
from report_pipeline.runner import generate

manifest = "data/brain_mri_5domain/cases.jsonl"
rows = [row for row in load_report_cases(manifest) if row.get("mri_domain") and row["split"] == "test"]
cache = "caches/five_domain_new"
identity = local_path(cache) / "identity.json"
write_json(identity, {"format": "five-domain-unadapted-control-v1", "manifest_sha256": sha256(local_path(manifest))})
output = "results/five_domain_20261121"
adapter = local_path(output) / "unadapted_new_test_adapter.pt"
state = torch.load(local_path("weights/domain_pilot/decoder_adapter.pt"), map_location="cpu", weights_only=True)
state["config"] = {**state["config"], "position_dim": 10}
state["adapter"]["position.weight"] = torch.nn.functional.pad(state["adapter"]["position.weight"], (0, 2))
state["cache_identity"] = sha256(identity)
save_checkpoint(adapter, state)
generate(rows, str(adapter), cache, f"{output}/unadapted_new_test_predictions.jsonl", "cuda:0", 256, resume=True)
PY
