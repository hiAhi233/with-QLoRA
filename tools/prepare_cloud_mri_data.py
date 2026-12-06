"""Build self-contained three-domain MRI pairs and five-domain report text.

The runtime manifests reference only files below this project.  External paths
are used solely by this one-time preparation command and are recorded in an
audit file for provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from report_pipeline.data import ROOT, load_cases, load_report_cases, patient_key, write_json


DEFAULT_GLI = Path(r"D:\图神经网络\小样本原型学习\数据集\RadGenome-Brain_MRI\BraTS_GLI")
DEFAULT_MEN = Path(r"E:\暂存\BraTS_MEN")
DEFAULT_MET = Path(r"E:\暂存\BraTS_MET")
DEFAULT_RADGENOME = Path(r"E:\暂存\RadGenome-Brain_MRI")
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}
SEQUENCES = ("t1n", "t1c", "t2w", "t2f")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def report_text(findings, impressions, case):
    impression = impressions[case]
    if isinstance(impression, dict):
        impression = impression["impression"]
    finding = findings[case]
    if not isinstance(finding, str) or not isinstance(impression, str):
        raise ValueError(f"Unexpected report structure: {case}")
    return f"Findings: {finding.strip()}\nImpression: {impression.strip()}"


def root_splits(path: Path):
    raw = read_json(path)
    output = {domain: {} for domain in ("MEN", "MET", "ISLES", "WMH")}
    for split, identifiers in raw.items():
        for name in identifiers:
            domain = case = None
            if name.startswith("BraTS-MEN-") and name.endswith("-t2f"):
                domain, case = "MEN", name[:-4]
            elif name.startswith("BraTS-MET-") and name.endswith("-t2f"):
                domain, case = "MET", name[:-4]
            elif name.startswith("sub-strokecase") and name.endswith("_dwi"):
                domain, case = "ISLES", name[:-4]
            elif name.startswith(("GE3T_", "Singapore_", "Utrecht_")) and name.endswith("_FLAIR"):
                domain, case = "WMH", name[:-6]
            if domain:
                prior = output[domain].setdefault(case, split)
                if prior != split:
                    raise ValueError(f"One case appears in multiple source splits: {case}")
    return output


def patient_disjoint(domain, case_splits):
    grouped = defaultdict(list)
    for case, split in case_splits.items():
        grouped[patient_key(case)].append((case, split))
    resolved, moved = {}, []
    for patient, cases in grouped.items():
        final = max((split for _, split in cases), key=SPLIT_PRIORITY.get)
        for case, original in cases:
            resolved[case] = final
            if original != final:
                moved.append({"domain": domain, "patient_id": patient, "case_id": case,
                              "original": original, "resolved": final})
    return resolved, moved


def isolate_report_holdouts(domain, case_splits, exposed_patients):
    """Keep report val/test patients unseen by localizer training and selection."""
    groups = defaultdict(list)
    for case, split in case_splits.items():
        groups[patient_key(case)].append((case, split))
    initial = {}
    for patient, cases in groups.items():
        values = {split for _, split in cases}
        if len(values) != 1:
            raise ValueError(f"Patient is not disjoint before localizer isolation: {patient}")
        initial[patient] = values.pop()
    targets = Counter(initial.values())
    assigned = {patient: ("train" if patient in exposed_patients else split)
                for patient, split in initial.items()}
    candidates = [patient for patient, split in assigned.items()
                  if split == "train" and patient not in exposed_patients]
    candidates.sort(key=lambda patient: hashlib.sha256(f"{domain}:{patient}".encode()).hexdigest())
    for split in ("test", "val"):
        deficit = targets[split] - sum(value == split for value in assigned.values())
        if deficit < 0 or deficit > len(candidates):
            raise ValueError(f"Cannot rebalance {domain}/{split}: deficit={deficit}")
        for patient in candidates[:deficit]:
            assigned[patient] = split
        del candidates[:deficit]
    output, changes = {}, []
    for patient, cases in groups.items():
        for case, original in cases:
            output[case] = assigned[patient]
            if original != assigned[patient]:
                changes.append({"domain": domain, "patient_id": patient, "case_id": case,
                                "original": original, "resolved": assigned[patient],
                                "reason": "localizer exposure isolation and deterministic rebalance"})
    return output, changes


def copy_checked(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            raise ValueError(f"Existing copied image has a different size: {destination}")
        return
    shutil.copy2(source, destination)
    if destination.stat().st_size != source.stat().st_size:
        raise OSError(f"Incomplete copy: {destination}")


def tumor_rows(domain, source: Path, resolved_splits, destination: Path):
    findings = read_json(source / "reports" / "global_finding.json")
    impressions = read_json(source / "reports" / "impression.json")
    available = sorted(set(findings) & set(impressions) & set(resolved_splits))
    rows = []
    for number, case in enumerate(available, 1):
        volumes = {}
        for sequence in SEQUENCES:
            filename = f"{case}-{sequence}.nii.gz"
            source_file = source / "images" / case / filename
            target = destination / "images" / case / filename
            copy_checked(source_file.resolve(strict=True), target)
            volumes[sequence] = target.relative_to(ROOT).as_posix()
        rows.append({
            "case_id": case,
            "patient_id": patient_key(case),
            "split": resolved_splits[case],
            "modality": "MRI",
            "domain": domain,
            "volumes": volumes,
            "report": report_text(findings, impressions, case),
        })
        if number % 25 == 0 or number == len(available):
            print(f"Copied {domain}: {number}/{len(available)}", flush=True)
    return rows


def text_rows_from_index(radgenome: Path, domain: str, splits):
    filename = "ISLES22/case_index.jsonl" if domain == "ISLES" else "WMH/case_index.jsonl"
    rows = []
    for item in jsonl(radgenome / filename):
        case = item["case_id"]
        if case not in splits:
            continue
        impression = item["impression"]
        if isinstance(impression, dict):
            impression = impression["impression"]
        rows.append({
            "case_id": case,
            "patient_id": case,
            "split": splits[case],
            "modality": "MRI",
            "domain": "ischemic stroke" if domain == "ISLES" else "white matter hyperintensity",
            "report": f"Findings: {item['global_finding'].strip()}\nImpression: {impression.strip()}",
        })
    return rows


def counts(rows):
    return {
        "split": dict(Counter(row["split"] for row in rows)),
        "domain": dict(Counter(row.get("domain", "unknown") for row in rows)),
        "domain_split": dict(Counter(f"{row.get('domain', 'unknown')}:{row['split']}" for row in rows)),
    }


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gli", type=Path, default=DEFAULT_GLI)
    parser.add_argument("--men", type=Path, default=DEFAULT_MEN)
    parser.add_argument("--met", type=Path, default=DEFAULT_MET)
    parser.add_argument("--radgenome", type=Path, default=DEFAULT_RADGENOME)
    parser.add_argument("--gli-manifest", default="data/radgenome/cases.jsonl")
    parser.add_argument("--three-domain-output", default="data/brain_mri_3domain")
    parser.add_argument("--text-output", default="data/report_text_5domain")
    parser.add_argument("--localizer-splits",
                        default="weights/localizer_archive/GLI_MET_MEN_K32/localizer_splits.jsonl")
    args = parser.parse_args()
    for source in (args.gli, args.men, args.met, args.radgenome):
        source.resolve(strict=True)

    gli_rows = load_cases(args.gli_manifest)
    split_source = root_splits(args.radgenome / "train_val_test_split.json")
    resolved, moved = {}, []
    for domain in ("MEN", "MET", "ISLES", "WMH"):
        resolved[domain], changes = patient_disjoint(domain, split_source[domain])
        moved.extend(changes)

    localizer_rows = jsonl(ROOT / args.localizer_splits)
    exposed = {patient_key(row["case_id"]) for row in localizer_rows
               if row["split"] in ("train", "val")}
    tumor_initial = {
        "GLI": {row["case_id"]: row["split"] for row in gli_rows},
        "MEN": resolved["MEN"],
        "MET": resolved["MET"],
    }
    isolated = {}
    for domain in ("GLI", "MEN", "MET"):
        isolated[domain], changes = isolate_report_holdouts(domain, tumor_initial[domain], exposed)
        moved.extend(changes)
    for row in gli_rows:
        row["split"] = isolated["GLI"][row["case_id"]]
        row["domain"] = "glioma"

    three_root = (ROOT / args.three_domain_output).resolve()
    if not three_root.is_relative_to(ROOT):
        raise ValueError("Three-domain output must stay inside the project")
    three_root.mkdir(parents=True, exist_ok=True)
    men_rows = tumor_rows("meningioma", args.men, isolated["MEN"], three_root)
    met_rows = tumor_rows("brain metastasis", args.met, isolated["MET"], three_root)
    three_rows = sorted(gli_rows + men_rows + met_rows,
                        key=lambda row: (SPLIT_PRIORITY[row["split"]], row["domain"], row["case_id"]))
    three_manifest = three_root / "cases.jsonl"
    write_jsonl(three_manifest, three_rows)
    load_cases(three_manifest.relative_to(ROOT))

    text_root = (ROOT / args.text_output).resolve()
    if not text_root.is_relative_to(ROOT):
        raise ValueError("Text output must stay inside the project")
    text_rows = [{key: value for key, value in row.items() if key != "volumes"} for row in three_rows]
    text_rows += text_rows_from_index(args.radgenome, "ISLES", resolved["ISLES"])
    text_rows += text_rows_from_index(args.radgenome, "WMH", resolved["WMH"])
    text_rows = sorted(text_rows, key=lambda row: (SPLIT_PRIORITY[row["split"]], row["domain"], row["case_id"]))
    text_manifest = text_root / "cases.jsonl"
    write_jsonl(text_manifest, text_rows)
    load_report_cases(text_manifest.relative_to(ROOT))

    audit = {
        "format": "cloud-training-data-v1",
        "source_roots": {"GLI": str(args.gli), "MEN": str(args.men), "MET": str(args.met),
                         "ISLES_WMH": str(args.radgenome)},
        "runtime_dependency": "All three-domain image paths are project-relative; the five-domain text manifest needs no images.",
        "patient_split_policy": "Visits are patient-disjoint. Report validation/test patients are also excluded from localizer training and selection; holdout patient counts are restored deterministically from unexposed training patients.",
        "localizer_exposed_patients": len(exposed),
        "moved_for_patient_disjointness": moved,
        "three_domain": counts(three_rows),
        "five_domain_text": counts(text_rows),
    }
    write_json(ROOT / "data" / "cloud_training_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
