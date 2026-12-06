"""Compare the four matched report generation arms on the fixed test split."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from report_pipeline.data import load_report_cases, write_json
from tools.compare_report_sections import read_predictions
from tools.semantic_report_ablation import measure


ROOT = Path("results")
OUTPUT = ROOT / "factorial_ablation_20261123"
PREVIOUS = ROOT / "localizer_ablation_20261122"
PATHS = {
    "neither": OUTPUT / "test_predictions.jsonl",
    "semantics_only": PREVIOUS / "uniform_raw" / "test_predictions.jsonl",
    "localization_only": ROOT / "semantic_ablation_20261122" / "visual_only" / "test_predictions.jsonl",
    "both": PREVIOUS / "localized_adm" / "test_predictions.jsonl",
}
# Coefficients in PATHS order.
CONTRASTS = {
    "localization_without_semantics": (-1, 0, 1, 0),
    "localization_with_semantics": (0, -1, 0, 1),
    "semantics_without_localization": (-1, 1, 0, 0),
    "semantics_with_localization": (0, 0, -1, 1),
    "both_vs_neither": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def main():
    rows = load_report_cases("data/brain_mri_5domain/cases.jsonl")
    if Counter(row["split"] for row in rows) != {"train": 702, "val": 94, "test": 199}:
        raise ValueError("Unexpected five-domain split")
    cases = {row["case_id"]: row for row in rows if row["split"] == "test"}
    if any(not row.get("patient_id") for row in cases.values()):
        raise ValueError("Patient IDs are required for cluster bootstrap")
    predictions = {name: read_predictions(path, cases) for name, path in PATHS.items()}
    domains = sorted({r["domain"] for r in cases.values()})
    groups = {"all": list(cases.values()),
              **{d: [row for row in cases.values() if row["domain"] == d] for d in domains}}
    scores = {arm: {name: measure(rows, lookup, domains) for name, rows in groups.items()}
              for arm, lookup in predictions.items()}

    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    case_scores = np.array([
        [scorer.score(row["report"], lookup[cid])["rougeL"].fmeasure
         for lookup in predictions.values()]
        for cid, row in cases.items()
    ])
    clusters = defaultdict(list)
    for i, row in enumerate(cases.values()):
        clusters[row["patient_id"]].append(i)
    clustered_totals = np.array([case_scores[indices].sum(axis=0) for indices in clusters.values()])
    sizes = np.array([len(indices) for indices in clusters.values()])
    resample = np.random.default_rng(0).integers(len(sizes), size=(5000, len(sizes)))
    boot_means = clustered_totals[resample].sum(axis=1) / sizes[resample].sum(axis=1, keepdims=True)

    bleus = np.array([scores[name]["all"]["BLEU-4"] for name in PATHS])
    contrasts = {
        name: {
            "BLEU-4": float(bleus @ coeffs),
            "ROUGE-L": float(case_scores.mean(axis=0) @ coeffs),
            "ROUGE-L_patient_bootstrap_95pct": np.quantile(boot_means @ coeffs, [0.025, 0.975]).tolist(),
        }
        for name, coeffs in CONTRASTS.items()
    }
    results = {
        "scale": "0..1",
        "patients": len(clusters),
        "cases": len(cases),
        "scope": "Single training seed. Bootstrap resamples patients and preserves paired arms and repeated visits.",
        "mention_scope": "Lexical mention checks; no adjudication or negation handling.",
        "arms": scores,
        "contrasts": contrasts,
    }
    write_json(OUTPUT / "comparison.json", results)
    with (OUTPUT / "report_comparisons.jsonl").open("w", encoding="utf-8") as stream:
        for cid, row in cases.items():
            example = {"case_id": cid, "domain": row["domain"], "reference": row["report"],
                       **{arm: lookup[cid] for arm, lookup in predictions.items()}}
            stream.write(json.dumps(example, ensure_ascii=False) + "\n")
    metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L"]
    with (OUTPUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "domain", "section", "cases", *metrics])
        for arm, arm_scores in scores.items():
            for domain, group in arm_scores.items():
                for section, values in (("whole_report", group), ("Findings", group["Findings"]),
                                        ("Impression", group["Impression"])):
                    writer.writerow([arm, domain, section, group["count"],
                                     *(f"{100 * values[key]:.4f}" for key in metrics)])
    print(json.dumps({"cases": results["cases"], "patients": results["patients"], "contrasts": contrasts}))


if __name__ == "__main__":
    main()

