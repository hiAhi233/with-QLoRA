"""Nested low-resource report experiments with fixed held-out patients."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from report_pipeline.data import load_report_cases, read_json, write_json
from tools.compare_report_sections import read_predictions
from tools.semantic_report_ablation import measure

TAG = "report_data_efficiency_20261124"
EXPERIMENT = Path("experiments") / TAG
RESULT = Path("results") / TAG
ARMS = {
    "neither": ("uniform_raw", False),
    "semantics_only": ("uniform_raw", True),
    "localization_only": ("localized_adm", False),
    "both": ("localized_adm", True),
}
SIZES = (400, 200, 100, 50)


def stable_key(value):
    return hashlib.sha256(("seed0:" + value).encode()).hexdigest()


def prepare():
    rows = load_report_cases("data/brain_mri_5domain/cases.jsonl")
    assert Counter(r["split"] for r in rows) == {"train": 702, "val": 94, "test": 199}
    patient_splits = defaultdict(set)
    train_patients = defaultdict(list)
    for row in rows:
        patient_splits[row["patient_id"]].add(row["split"])
        if row["split"] == "train":
            train_patients[row["patient_id"]].append(row)
    assert all(len(splits) == 1 for splits in patient_splits.values())
    # One examination per sampled patient keeps the small-data sample independent.
    representatives = [
        min(visits, key=lambda r: stable_key(r["case_id"])) for visits in train_patients.values()
    ]
    groups = defaultdict(list)
    for row in sorted(representatives, key=lambda r: stable_key(r["case_id"])):
        groups[row["domain"]].append(row)
    domains = sorted(groups)
    weights = {d: len(groups[d]) / len(representatives) for d in domains}
    selected, counts = [], Counter()
    for i in range(max(SIZES)):
        domain = max(domains, key=lambda d: (weights[d] * (i + 1) - counts[d], d))
        selected.append(groups[domain][counts[domain]])
        counts[domain] += 1
    audit = {
        "seed": 0, "order": list(SIZES), "arms": list(ARMS), "train_available_cases": 702,
        "sampling": "Nested, domain-proportional, patient-disjoint subsets; one deterministically selected examination per sampled patient.",
        "repetitions": 1, "alignment_epochs": 2, "joint_epochs": 3,
        "protocol": "Same fixed learning rates, early stopping, batch=1, accumulation=16 and max_new_tokens=256 as the 702-case arms. Smaller sets imply fewer optimizer updates.",
        "subsets": {},
    }
    heldout = [r for r in rows if r["split"] != "train"]
    cfg = read_json("configs/report_biomistral_five_domain.json")
    for size in SIZES:
        subset = selected[:size]
        manifest = EXPERIMENT / f"n{size}/cases.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset + heldout)
        if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing to replace an existing split: {manifest}")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(content, encoding="utf-8")
        audit["subsets"][str(size)] = {
            "train": size, "val": 94, "test": 199,
            "train_domains": dict(Counter(r["domain"] for r in subset)),
            "train_case_ids": [r["case_id"] for r in subset],
            "manifest_sha256": hashlib.sha256(content.encode()).hexdigest(),
        }
        for arm, (cache, semantic) in ARMS.items():
            write_json(EXPERIMENT / f"n{size}/{arm}.json", {**cfg, "use_semantic": semantic})
    write_json(EXPERIMENT / "protocol.json", audit)
    return rows


def run_command(arguments, log):
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-m", "report_pipeline", *arguments],
                                 stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Job failed with exit {process.returncode}; see {log}")


def execute():
    rows = prepare()
    cases = {r["case_id"]: r for r in rows if r["split"] == "test"}
    domains = sorted({r["domain"] for r in rows})
    for size in SIZES:
        manifest = str(EXPERIMENT / f"n{size}/cases.jsonl")
        for arm, (cache_name, semantic) in ARMS.items():
            run = Path("runs") / TAG / f"n{size}" / arm
            out = RESULT / f"n{size}" / arm
            out.mkdir(parents=True, exist_ok=True)
            log = out / "run.log"
            cache = f"caches/localizer_ablation_20261122/{cache_name}"
            config = str(EXPERIMENT / f"n{size}/{arm}.json")
            for stage, epochs in (("align", 2), ("joint", 3)):
                target = run / stage
                if (target / "status.json").exists():
                    continue
                write_json(RESULT / "progress.json", {
                    "scale": size, "arm": arm, "stage": stage, "updated_unix": time.time(),
                })
                args = ["train", "--cache-only-manifest", "--manifest", manifest,
                        "--config", config, "--cache", cache, "--output", str(target),
                        "--stage", stage, "--epochs", str(epochs), "--batch-size", "1",
                        "--accumulation", "16"]
                if (target / "last.pt").exists():
                    args.extend(["--resume", str(target / "last.pt")])
                elif stage == "joint":
                    args.extend(["--initialize", str(run / "align/best.pt")])
                run_command(args, log)
            write_json(RESULT / "progress.json", {
                "scale": size, "arm": arm, "stage": "generate", "updated_unix": time.time(),
            })
            checkpoint = run / "joint/best.pt"
            predictions = out / "test_predictions.jsonl"
            run_command(["generate", "--cache-only-manifest", "--manifest", manifest,
                         "--split", "test", "--checkpoint", str(checkpoint), "--cache", cache,
                         "--output", str(predictions), "--max-new-tokens", "256", "--resume"], log)
            lookup = read_predictions(predictions, cases)
            scores = {"scale": "0..1", "all": measure(list(cases.values()), lookup, domains),
                      "domains": {d: measure([r for r in cases.values() if r["domain"] == d], lookup, domains)
                                  for d in domains}}
            write_json(out / "metrics.json", scores)
            write_json(out / "checkpoint.json", {
                "path": checkpoint.as_posix(),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            })
            print(f"Completed n={size} {arm}: {scores['all']['BLEU-4']:.4f}, {scores['all']['ROUGE-L']:.4f}", flush=True)
        summaries = {arm: read_json(RESULT / f"n{size}/{arm}/metrics.json") for arm in ARMS}
        write_json(RESULT / f"n{size}/comparison.json", summaries)
    write_json(RESULT / "progress.json", {"complete": True, "updated_unix": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        execute()

