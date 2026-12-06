"""Evaluate matched and swapped BiomedCLIP evidence on the fixed five-domain test split."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from report_pipeline.data import load_report_cases, write_json
from tools.compare_report_sections import normalized, read_predictions, sides, sites
from tools.evaluate_five_domain_report import SECTIONS, lexical, report_concepts


BASE = "localizer_ablation_20261122"
TAG = "semantic_ablation_20261122"
CACHE = Path("caches") / BASE / "localized_adm"
MATCHED = Path("results") / BASE / "localized_adm" / "test_predictions.jsonl"
OUTPUT = Path("results") / TAG
SWAPS = ("within_domain", "across_domains")


def donor_assignments(cases):
    groups = defaultdict(list)
    for row in sorted(cases, key=lambda row: row["case_id"]):
        groups[row["domain"]].append(row["case_id"])
    rng = random.Random(0)
    blocks = []
    within = {}
    for domain in sorted(groups):
        group = groups[domain]
        if len(group) < 2:
            raise ValueError(f"Within-domain swapping needs two cases in {domain}")
        rng.shuffle(group)
        within.update(zip(group, group[1:] + group[:1]))
        blocks.append(group)
    order = [cid for block in blocks for cid in block]
    offset = max(map(len, blocks))
    if 2 * offset > len(order):
        raise ValueError("No one-to-one cross-domain swap exists")
    across = dict(zip(order, order[offset:] + order[:offset]))
    domains = {row["case_id"]: row["domain"] for row in cases}
    if any(domains[cid] == domains[donor] for cid, donor in across.items()):
        raise ValueError("Cross-domain donor mapping is invalid")
    return dict(zip(SWAPS, (within, across)))


def generate(cases, device, limit):
    from lesion_detector.io import sha256
    from report_pipeline.data import collate_evidence
    from report_pipeline.model import ReportModel, autocast_context, load_decoder
    from report_pipeline.runner import decoder_identity, make_dataset
    import torch

    checkpoint = Path("runs") / BASE / "localized_adm" / "joint" / "best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if (state.get("format") != "biomistral-adm-report-v1" or not config["use_semantic"]
            or "section_instructions" in config
            or state["decoder_identity"] != decoder_identity(config)
            or state["cache_identity"] != sha256(CACHE / "identity.json")):
        raise ValueError("Checkpoint, cache or decoder does not match the original semantic arm")
    visual_config = json.loads((Path("experiments") / TAG / "visual_only.json").read_text())
    if visual_config != {**config, "use_semantic": False}:
        raise ValueError("The formal ablation must change only use_semantic")

    donors = donor_assignments(cases)
    lm, tokenizer = load_decoder(config, device)
    model = ReportModel(lm, tokenizer, config)
    model.restore_adapter(state["adapter"])
    rows = [{k: v for k, v in row.items() if k != "report"} for row in cases]
    dataset = make_dataset(rows, CACHE, tokenizer, config)
    indices = {row["case_id"]: i for i, row in enumerate(rows)}
    output = OUTPUT / "smoke" if limit is not None else OUTPUT
    write_json(output / "semantic_donors.json", donors)
    for condition, donor_map in donors.items():
        path = output / condition / "test_predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        completed = {r["case_id"] for r in previous}
        if len(completed) != len(previous) or any(donor_map[r["case_id"]] != r["donor_id"] for r in previous):
            raise ValueError(f"Existing predictions disagree with donor assignment: {path}")
        with path.open("a", encoding="utf-8") as stream:
            for i, row in enumerate(rows[:limit]):
                cid = row["case_id"]
                if cid in completed:
                    continue
                donor_id = donor_map[cid]
                item = dataset[i]
                other = dataset[indices[donor_id]]
                item.update(semantic=other["semantic"], scores=other["scores"])
                with autocast_context(device):
                    prediction = model.generate_report(collate_evidence([item]), 256)
                stream.write(json.dumps({"case_id": cid, "donor_id": donor_id, "prediction": prediction},
                                        ensure_ascii=False) + "\n")
                stream.flush()
                completed.add(cid)
                print(f"{condition}: {len(completed)}/{len(rows[:limit])}", flush=True)


def sections(text):
    match = SECTIONS.fullmatch(text)
    return match.groups() if match else ("", "")


def measure(group, predictions, domains):
    stats = lexical(group, predictions)
    references = [sections(row["report"]) for row in group]
    outputs = [sections(predictions[row["case_id"]]) for row in group]
    repeats = Counter(normalized(predictions[row["case_id"]]) for row in group)
    stats["unique_reports"] = len(repeats)
    stats["largest_identical_report_group"] = max(repeats.values())
    stats["cases_with_repeated_report"] = sum(count for count in repeats.values() if count > 1)
    for i, section in enumerate(("Findings", "Impression")):
        rows = [{"case_id": row["case_id"], "report": refs[i]} for row, refs in zip(group, references)]
        section_stats = lexical(rows, {row["case_id"]: pred[i] for row, pred in zip(group, outputs)})
        section_stats.pop("both_sections_nonempty")
        for name, extract in (("laterality", sides), ("site", sites)):
            values = [(extract(ref[i]), extract(pred[i])) for ref, pred in zip(references, outputs)]
            section_stats[f"{name}_mention_exact"] = {
                "matched": sum(bool(ref) and ref == pred for ref, pred in values),
                "eligible": sum(bool(ref) for ref, _ in values),
            }
        stats[section] = section_stats
    reference_mentions = [report_concepts(row["report"]) for row in group]
    predicted_mentions = [report_concepts(predictions[row["case_id"]]) for row in group]
    stats["impression_disease_mention_f1"] = {}
    for domain in domains:
        pairs = [(domain in ref, domain in pred) for ref, pred in zip(reference_mentions, predicted_mentions)]
        support = sum(a + b for a, b in pairs)
        stats["impression_disease_mention_f1"][domain] = 2 * sum(a and b for a, b in pairs) / support if support else None
    return stats


def summarize(cases, with_swaps):
    by_id = {row["case_id"]: row for row in cases}
    files = {"visual_only": OUTPUT / "visual_only" / "test_predictions.jsonl", "matched": MATCHED}
    if with_swaps:
        files.update({condition: OUTPUT / condition / "test_predictions.jsonl" for condition in SWAPS})
    predictions = {name: read_predictions(path, by_id) for name, path in files.items()}
    domains = sorted({row["domain"] for row in cases})
    groups = {"all": cases, **{domain: [row for row in cases if row["domain"] == domain] for domain in domains}}
    result = {
        "scale": "0..1", "case_count": len(cases),
        "mention_scope": "Lexical mention checks; no adjudication or negation handling.",
        "arms": {name: {label: measure(group, lookup, domains) for label, group in groups.items()}
                 for name, lookup in predictions.items()},
    }
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    bootstrap = np.random.default_rng(0).integers(len(cases), size=(2000, len(cases)))
    result["matched_minus_other_rouge_l"] = {}
    for name, other in predictions.items():
        if name == "matched":
            continue
        diffs = np.array([scorer.score(row["report"], predictions["matched"][row["case_id"]])["rougeL"].fmeasure
                          - scorer.score(row["report"], other[row["case_id"]])["rougeL"].fmeasure
                          for row in cases])
        result["matched_minus_other_rouge_l"][name] = {
            "mean": float(diffs.mean()), "case_bootstrap_95pct": np.quantile(diffs[bootstrap].mean(1), [.025, .975]).tolist(),
        }
    if with_swaps:
        donors = donor_assignments(cases)["across_domains"]
        result["cross_domain_donor_mention"] = {}
        for name in ("matched", "across_domains"):
            result["cross_domain_donor_mention"][name] = sum(
                by_id[donors[cid]]["domain"] in report_concepts(predictions[name][cid]) for cid in by_id)
    write_json(OUTPUT / ("comparison.json" if with_swaps else "formal_comparison.json"), result)
    path = OUTPUT / ("report_comparisons.jsonl" if with_swaps else "formal_report_comparisons.jsonl")
    path.write_text("".join(json.dumps({
        "case_id": cid, "domain": row["domain"], "reference": row["report"],
        **{name: lookup[cid] for name, lookup in predictions.items()},
    }, ensure_ascii=False) + "\n" for cid, row in by_id.items()), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "formal", "summarize"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    rows = load_report_cases("data/brain_mri_5domain/cases.jsonl")
    counts = Counter(row["split"] for row in rows)
    if counts != {"train": 702, "val": 94, "test": 199}:
        raise ValueError(f"Unexpected ablation split: {counts}")
    cases = [row for row in rows if row["split"] == "test"]
    if args.action == "generate":
        generate(cases, args.device, args.limit)
    else:
        summarize(cases, with_swaps=args.action == "summarize")


if __name__ == "__main__":
    main()

