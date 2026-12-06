"""Compare two frozen test prediction files against the same reference cases."""
import argparse
from collections import Counter
import json
import re
from statistics import mean

from nltk.translate.bleu_score import corpus_bleu
from rouge_score.rouge_scorer import RougeScorer

from report_pipeline.data import load_cases, local_path, split_report_sections, write_json
from tools.section_evidence_audit import DISEASES, disease_hits


SITES = ("frontal", "temporal", "parietal", "occipital", "insular", "cerebellar", "thalamic",
         "thalamus", "cerebellopontine angle", "basal ganglia")
SITE_PATTERN = "|".join(SITES)
SIDE_SITE = re.compile(
    rf"\b(left|right|bilateral)\s+(?:{SITE_PATTERN}|cerebral hemisphere|cerebellum)\b|"
    rf"\b({SITE_PATTERN})\b[^.;,]{{0,16}}\bon the (left|right)\b", re.I)


def read_predictions(path, cases):
    rows = [json.loads(line) for line in local_path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {row["case_id"]: row["prediction"] for row in rows}
    if len(rows) != len(by_id) or set(by_id) != set(cases):
        raise ValueError(f"Predictions do not match the test cases: {path}")
    return by_id


def sides(text):
    matched = {first or last for first, _, last in SIDE_SITE.findall(text.lower())}
    return (matched - {"bilateral"}) | ({"left", "right"} if "bilateral" in matched else set())


def sites(text):
    found = set(re.findall(rf"\b(?:{SITE_PATTERN})\b", text.lower()))
    return {{"thalamic": "thalamus"}.get(site, site) for site in found}


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def score(cases, predictions):
    reference = {cid: split_report_sections(row["report"]) for cid, row in cases.items()}
    generated = {}
    invalid = 0
    for cid, text in predictions.items():
        match = re.fullmatch(r"\s*Findings:\s*(.*?)\s*Impression:\s*(.*?)\s*", text, re.I | re.S)
        findings, impression = (part.strip() for part in match.groups()) if match else ("", "")
        generated[cid] = {"Findings": findings, "Impression": impression}
        invalid += not (findings and impression)
    result = {"cases": len(cases), "empty_or_invalid_report": invalid}
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    for section in ("Findings", "Impression"):
        refs = [reference[cid][section] for cid in cases]
        preds = [generated[cid][section] for cid in cases]
        result[section] = {
            "BLEU-4": corpus_bleu([[x.lower().split()] for x in refs], [x.lower().split() for x in preds]),
            "ROUGE-L": mean(scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(refs, preds)),
            "unique_normalized": len({normalized(text) for text in preds if text}),
            "nonempty": sum(bool(text) for text in preds),
        }
    for name, extract in (("findings_laterality", sides), ("findings_region", sites)):
        expected = {cid: extract(parts["Findings"]) for cid, parts in reference.items()}
        eligible = [cid for cid, values in expected.items() if values]
        actual = {cid: extract(generated[cid]["Findings"]) for cid in eligible}
        result[name] = {"matched": sum(actual[cid] == expected[cid] for cid in eligible),
                        "reported": sum(bool(values) for values in actual.values()),
                        "reference_eligible": len(eligible)}
    joint_sides = [(sides(part["Findings"]), sides(part["Impression"])) for part in generated.values()]
    comparable = [(left, right) for left, right in joint_sides if left and right]
    result["cross_section_laterality"] = {
        "conflicts": sum(left.isdisjoint(right) for left, right in comparable),
        "both_sections_explicit": len(comparable),
    }
    confusion = {domain: Counter() for domain in DISEASES}
    for cid, row in cases.items():
        candidates = disease_hits(generated[cid]["Impression"])
        classified = candidates[0] if len(candidates) == 1 else "ambiguous_or_missing"
        confusion[row["domain"]][classified] += 1
    f1 = {}
    for domain, counts in confusion.items():
        tp = counts[domain]
        predicted = sum(other[domain] for other in confusion.values())
        f1[domain] = 2 * tp / (sum(counts.values()) + predicted)
    result["impression_disease_keyword"] = {"correct": sum(counts[d] for d, counts in confusion.items()),
                                           "macro_f1": mean(f1.values()), "confusion": confusion}
    result["findings_first_sentence_left_frontal"] = sum(bool(re.search(
        r"\bleft frontal\b", re.split(r"(?<=[.!?])\s+", parts["Findings"], maxsplit=1)[0], re.I))
        for parts in generated.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--sectioned", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases = {r["case_id"]: r for r in load_cases(args.manifest) if r["split"] == "test"}
    result = {
        key: score(cases, read_predictions(path, cases))
        for key, path in (("whole_report", args.baseline), ("sectioned", args.sectioned))
    }
    write_json(local_path(args.output), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
