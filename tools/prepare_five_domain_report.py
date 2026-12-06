"""Freeze the five-domain report splits and package only the added MRI sequences."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
import tarfile

from lesion_detector.io import sha256
from report_pipeline.data import patient_key, write_json
from tools.prepare_domain_pilot import DOMAINS, EXPERIMENTS, ROOT, add_file, jsonl


WMH_DEV = {"GE3T_116", "GE3T_101", "GE3T_112", "GE3T_105", "GE3T_132"}
MANIFEST = "data/brain_mri_5domain/cases.jsonl"
AUDIT = "data/brain_mri_5domain/split_audit.json"


def patient(case_id):
    return re.sub(r"_ses-\d+$", "", patient_key(case_id))


def collect(source):
    old = jsonl(ROOT / "data/brain_mri_3domain/cases.jsonl")
    for row in old:
        for name in ("case_id", "patient_id", "split", "domain", "modality", "report"):
            if not row.get(name):
                raise ValueError(f"Missing {name} for {row['case_id']}")
    if Counter(row["split"] for row in old) != {"train": 485, "val": 70, "test": 142}:
        raise ValueError("Three-domain source split differs from the original run")
    report_rows = jsonl(ROOT / "data/report_text_5domain/cases.jsonl")
    rows = [{key: value for key, value in row.items() if key != "volumes"} for row in old]
    files, omitted = {}, {}
    for domain, (folder, label, modalities, _) in DOMAINS.items():
        images = {row["case_id"]: row["images"] for row in jsonl(source / folder / "case_index.jsonl")}
        detector_rows = jsonl(EXPERIMENTS / f"data_{domain}/dataset.jsonl")
        exposed = {patient(row["case_id"].split(":", 1)[-1])
                   for row in detector_rows if row["split"] in {"train", "val"}}
        omitted[domain] = []
        candidate_rows = [row for row in report_rows if row["domain"] == label]
        if domain == "wmh" and not WMH_DEV <= {row["case_id"] for row in candidate_rows
                                               if row["split"] == "test"}:
            raise ValueError("Exploratory WMH cases must come from the original WMH test split")
        for row in candidate_rows:
            cid, split = row["case_id"], row["split"]
            patient_id = patient(cid)
            if domain == "wmh" and split == "val":
                omitted[domain].append(cid)
                continue
            if domain == "isles" and split == "val" and patient_id in exposed:
                omitted[domain].append(cid)
                continue
            if cid in WMH_DEV:
                split = "val"
            if split != "train" and patient_id in exposed:
                raise ValueError(f"Report holdout exposed to localizer training or selection: {cid}")
            volumes = {}
            for seq in modalities:
                relative = f"data/brain_mri_5domain/{domain}/{cid}/{seq}.nii.gz"
                files[relative] = (source / images[cid][seq]).resolve(strict=True)
                volumes[seq] = relative
            rows.append({**row, "split": split, "patient_id": patient_id, "mri_domain": domain,
                         "sequence_names": list(modalities), "volumes": volumes})
    patients = {}
    for row in rows:
        key = patient(row["patient_id"])
        if patients.setdefault(key, row["split"]) != row["split"]:
            raise ValueError(f"Patient overlaps splits: {key}")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate report cases")
    counts = {split: dict(sorted(Counter(row["domain"] for row in rows
                                        if row["split"] == split).items()))
              for split in ("train", "val", "test")}
    if {split: sum(values.values()) for split, values in counts.items()} != {
            "train": 702, "val": 94, "test": 199}:
        raise ValueError(f"Unexpected five-domain counts: {counts}, omitted: {omitted}")
    return rows, files, {"counts": counts, "excluded_original_validation": omitted,
                         "wmh_exploratory_to_validation": sorted(WMH_DEV)}


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(f"MedRRG_Cloud/{name}")
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, files, audit = collect(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    archive_path = args.output / "05_new_domain_paired.tar"
    partial = archive_path.with_suffix(".partial")
    manifest = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    with tarfile.open(partial, "w") as archive:
        add_bytes(archive, MANIFEST, manifest)
        add_bytes(archive, AUDIT, json.dumps(audit, ensure_ascii=False, indent=2).encode("utf-8"))
        for relative, path in files.items():
            add_file(archive, path, relative)
    partial.replace(archive_path)
    (args.output / "NEW_DOMAIN_SHA256.txt").write_text(
        f"{sha256(archive_path)}  {archive_path.name}\n", encoding="ascii")
    (ROOT / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / MANIFEST).write_bytes(manifest)
    write_json(ROOT / AUDIT, audit)
    print(json.dumps(audit, indent=2), flush=True)
    print(f"{archive_path}: {archive_path.stat().st_size / 1024**2:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
