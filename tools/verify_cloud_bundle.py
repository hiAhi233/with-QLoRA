"""Verify the extracted offline cloud-training bundle before renting GPU time."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import torch

from lesion_detector.io import sha256
from report_pipeline.data import ROOT, load_cases, load_report_cases, patient_key, read_json, write_json


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def verify_manifest_hashes(directory: Path, fast: bool):
    manifest = directory / "download_manifest.json"
    if not manifest.is_file():
        return {"manifest": False, "checked": []}
    data = read_json(manifest)
    checked = []
    for name, expected_size in data.get("files", {}).items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != expected_size:
            raise OSError(f"Missing or wrong-sized model file: {path}")
        expected_hash = data.get("sha256", {}).get(name)
        if expected_hash and not fast and sha256(path) != expected_hash:
            raise OSError(f"Model SHA256 mismatch: {path}")
        checked.append(name)
    return {"manifest": True, "checked": checked, "full_hash": not fast}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="Check sizes but skip large-file SHA256")
    parser.add_argument("--skip-biomistral", action="store_true", help="For local pre-packaging checks only")
    args = parser.parse_args()

    three = load_cases("data/brain_mri_3domain/cases.jsonl")
    text = load_report_cases("data/report_text_5domain/cases.jsonl")
    three_counts = Counter(row["split"] for row in three)
    text_counts = Counter(row["split"] for row in text)
    if three_counts != Counter({"train": 485, "val": 70, "test": 142}):
        raise ValueError(f"Unexpected three-domain counts: {three_counts}")
    if text_counts != Counter({"train": 702, "val": 101, "test": 204}):
        raise ValueError(f"Unexpected five-domain text counts: {text_counts}")

    localizer_dir = ROOT / "weights/localizer_archive/GLI_MET_MEN_K32"
    localizer_rows = lines(localizer_dir / "localizer_splits.jsonl")
    exposed = {patient_key(row["case_id"]) for row in localizer_rows if row["split"] in ("train", "val")}
    holdout_overlap = {}
    for split in ("val", "test"):
        patients = {patient_key(row.get("patient_id", row["case_id"])) for row in three if row["split"] == split}
        holdout_overlap[split] = sorted(patients & exposed)
        if holdout_overlap[split]:
            raise ValueError(f"Localizer exposure in report {split}: {holdout_overlap[split]}")

    checkpoint = localizer_dir / "checkpoint_selected.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_profile = read_json(ROOT / "configs/evidence_mri_triple.json")["input_profile"]
    if state.get("input_profile") != expected_profile:
        raise ValueError("Triple localizer input profile mismatch")

    required = [
        ROOT / "weights/biomedclip/open_clip_pytorch_model.bin",
        ROOT / "weights/biomedclip/open_clip_config.json",
        ROOT / "weights/biomedbert/config.json",
        ROOT / "weights/biomedbert/vocab.txt",
        ROOT / "weights/dinov2/model.safetensors",
        checkpoint,
    ]
    if not args.skip_biomistral:
        required += [
            ROOT / "weights/biomistral/pytorch_model.bin",
            ROOT / "weights/biomistral/config.json",
            ROOT / "weights/biomistral/tokenizer.model",
            ROOT / "weights/biomistral/tokenizer.json",
        ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing bundle files:\n" + "\n".join(missing))

    weight_checks = {}
    for name in ("biomedclip", "dinov2"):
        weight_checks[name] = verify_manifest_hashes(ROOT / "weights" / name, args.fast)
    if not args.skip_biomistral:
        weight_checks["biomistral"] = verify_manifest_hashes(ROOT / "weights/biomistral", args.fast)
    archive_manifest = read_json(ROOT / "weights/localizer_archive/manifest.json")
    record = next(row for row in archive_manifest["checkpoints"] if row["name"] == "GLI_MET_MEN_K32")
    if checkpoint.stat().st_size != record["bytes"] or (not args.fast and sha256(checkpoint) != record["sha256"]):
        raise OSError("Triple localizer checkpoint integrity failure")

    config = read_json(ROOT / "configs/report_biomistral_cloud.json")
    if Path(config["language_model_dir"]).is_absolute() or config["language_model_dir"] != "weights/biomistral":
        raise ValueError("Cloud BioMistral path must be project-relative")
    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    result = {
        "status": "passed",
        "three_domain_counts": dict(three_counts),
        "five_domain_text_counts": dict(text_counts),
        "report_holdout_localizer_overlap": holdout_overlap,
        "localizer_input_profile": expected_profile,
        "weight_checks": weight_checks,
        "free_disk_gib": free_gib,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json(ROOT / "bundle_verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
