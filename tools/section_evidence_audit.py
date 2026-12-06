"""Probe the existing report checkpoint with matched, swapped and absent evidence."""
import argparse
from collections import defaultdict
import json
import random
import re

import numpy as np
import torch

from lesion_detector.io import sha256
from report_pipeline.data import (collate_evidence, load_cases, local_path, read_json,
                                  split_report_sections, write_json)
from report_pipeline.model import ReportModel, autocast_context, load_decoder
from report_pipeline.runner import make_dataset


DISEASES = {
    "glioma": ("glioma", "glioblastoma"),
    "meningioma": ("meningioma",),
    "brain metastasis": ("metastasis",),
}
PATTERNS = {
    "glioma": r"\bglioma\b|\bglioblastoma\b|\bgbm\b",
    "meningioma": r"\bmeningiomas?\b",
    "brain metastasis": r"\bmetasta\w*\b",
}


def disease_hits(report):
    impression = re.split(r"\bimpression:\s*", report, maxsplit=1, flags=re.I)[-1]
    return [domain for domain, pattern in PATTERNS.items() if re.search(pattern, impression, re.I)]


def summarize(records):
    summary = {}
    for condition in ("matched", "swapped", "none"):
        diagnoses = []
        for row in records:
            try:
                parts = split_report_sections(row[condition])
            except ValueError:
                continue
            diagnoses.append((row, disease_hits(parts["Impression"])))
        summary[condition] = {
            "valid_two_section_reports": len(diagnoses),
            "unique_reports": len({row[condition] for row in records}),
            "correct_disease_keyword": sum(hits == [r["domain"]] for r, hits in diagnoses),
            "donor_disease_keyword": sum(hits == [r["donor_domain"]] for r, hits in diagnoses),
            "left_frontal_findings": sum(bool(re.search(r"\bleft frontal\b", r[condition].splitlines()[0], re.I))
                                         for r in records if r[condition].splitlines()),
            "case_count": len(records),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--concepts", default="configs/concepts_mri.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-domain", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cache = local_path(args.cache)
    state = torch.load(local_path(args.checkpoint), map_location="cpu", weights_only=True)
    if state["cache_identity"] != sha256(cache / "identity.json"):
        raise ValueError("Evidence cache identity differs from the checkpoint")
    grouped = defaultdict(list)
    for row in load_cases(args.manifest):
        if row["split"] == "val":
            grouped[row["domain"]].append(row)
    ordered = tuple(DISEASES)
    rng = random.Random(0)
    selected = [rng.sample(sorted(grouped[domain], key=lambda row: row["case_id"]), args.per_domain)
                for domain in ordered]
    concept_ids = [item["id"] for item in read_json(local_path(args.concepts))["concepts"]]
    semantic_counts = {domain: dict.fromkeys(ordered, 0) for domain in ordered}
    for domain, rows in grouped.items():
        for row in rows:
            with np.load(cache / f"{row['case_id']}.npz", allow_pickle=False) as data:
                scores = data["scores"]
                predicted = max(ordered, key=lambda candidate: max(
                    scores[concept_ids.index(concept)] for concept in DISEASES[candidate]))
                semantic_counts[domain][predicted] += 1

    output = local_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "biomedclip_confusion.json", semantic_counts)
    print(json.dumps({"validation_semantic_confusion": semantic_counts}), flush=True)
    config = state["config"]
    state_use_semantic = config["use_semantic"]
    lm, tokenizer = load_decoder(config, args.device)
    model = ReportModel(lm, tokenizer, config)
    model.restore_adapter(state["adapter"])
    flat = [row for group in selected for row in group]
    dataset = make_dataset([{**row, "report": ""} for row in flat], cache, tokenizer, config)
    records = []
    path = output / "predictions.jsonl"
    evidence_keys = ("visual", "positions", "semantic", "scores")
    for i, row in enumerate(flat):
        donor = (i + args.per_domain) % len(flat)
        current = dataset[i]
        donor_item = dataset[donor]
        record = {"case_id": row["case_id"], "domain": row["domain"],
                  "donor_id": flat[donor]["case_id"], "donor_domain": flat[donor]["domain"]}
        for condition in ("matched", "swapped", "none"):
            item = dict(current)
            if condition == "swapped":
                item.update({key: donor_item[key] for key in evidence_keys})
            if condition == "none":
                item.update(visual=item["visual"][:0], positions=item["positions"][:0])
            model.config["use_semantic"] = condition != "none" and state_use_semantic
            with autocast_context(args.device):
                record[condition] = model.generate_report(collate_evidence([item]), 256)
        records.append(record)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Audited {len(records)}/{len(flat)} validation cases", flush=True)
    summary = summarize(records)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
