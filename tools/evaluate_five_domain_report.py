"""Report per-domain text metrics and a paired comparison on the old tumor holdout."""
import argparse
from collections import Counter
import re
from statistics import mean

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score.rouge_scorer import RougeScorer

from report_pipeline.data import load_report_cases, local_path, write_json
from tools.compare_report_sections import read_predictions, score
from tools.section_evidence_audit import DISEASES, disease_hits


STROKE = "ischemic stroke"
WMH = "white matter hyperintensity"
CONCEPTS = {
    STROKE: re.compile(r"\b(?:infarct\w*|isch[ae]emi\w*|stroke)\b", re.I),
    WMH: re.compile(
        r"\b(?:white matter (?:\w+ ){0,3}(?:hyperintensit\w*|lesions?|changes?|degeneration)|"
        r"leukoaraiosis|small[- ]vessel disease|microangiopath\w*)\b", re.I),
}
SECTIONS = re.compile(r"\s*Findings:\s*(.*?)\s*Impression:\s*(.*?)\s*", re.I | re.S)


def lexical(cases, predictions):
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    pairs = [(row["report"], predictions[row["case_id"]]) for row in cases]
    references = [[ref.lower().split()] for ref, _ in pairs]
    hypotheses = [pred.lower().split() for _, pred in pairs]
    complete = [SECTIONS.fullmatch(pred) for _, pred in pairs]
    result = {
        "count": len(cases),
        "ROUGE-L": mean(scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in pairs),
        "both_sections_nonempty": sum(bool(match and all(part.strip() for part in match.groups()))
                                      for match in complete),
    }
    for n in range(1, 5):
        # NLTK's method0 preserves corpus BLEU's unsmoothed scale.
        result[f"BLEU-{n}"] = corpus_bleu(references, hypotheses, weights=(1 / n,) * n,
                                         smoothing_function=SmoothingFunction().method0)
    return result


def report_concepts(text):
    match = SECTIONS.fullmatch(text)
    impression = match[2] if match else ""
    return sorted(set(disease_hits(impression)) | {
        domain for domain, pattern in CONCEPTS.items() if pattern.search(impression)})


def mention_audit(cases, predictions):
    counts = Counter()
    for row in cases:
        reference = report_concepts(row["report"])
        predicted = report_concepts(predictions[row["case_id"]])
        counts["reference_has_domain_mention"] += row["domain"] in reference
        counts["prediction_has_domain_mention"] += row["domain"] in predicted
        counts["prediction_has_tumor_mention"] += any(domain in DISEASES for domain in predicted)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tumor-baseline", required=True)
    parser.add_argument("--new-domain-baseline")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cases = {row["case_id"]: row for row in load_report_cases(args.manifest) if row["split"] == "test"}
    predictions = read_predictions(args.predictions, cases)
    tumor_cases = {cid: row for cid, row in cases.items() if row["domain"] in DISEASES}
    baseline = read_predictions(args.tumor_baseline, tumor_cases)
    tumor_new = {cid: predictions[cid] for cid in tumor_cases}
    result = {"scale": "0..1", "tokenizer": "lowercase_whitespace",
              "all_five_domains": lexical(list(cases.values()), predictions), "domains": {}}
    for domain in sorted({row["domain"] for row in cases.values()}):
        rows = [row for row in cases.values() if row["domain"] == domain]
        result["domains"][domain] = lexical(rows, predictions)
        if domain in CONCEPTS:
            result["domains"][domain]["impression_keyword_mentions"] = mention_audit(rows, predictions)
    result["paired_original_tumor_holdout"] = {
        "original_three_domain": {"whole_report": lexical(list(tumor_cases.values()), baseline),
                                  "sections_and_keywords": score(tumor_cases, baseline)},
        "five_domain": {"whole_report": lexical(list(tumor_cases.values()), tumor_new),
                        "sections_and_keywords": score(tumor_cases, tumor_new)},
    }
    if args.new_domain_baseline:
        controls = read_predictions(args.new_domain_baseline,
                                    {cid: row for cid, row in cases.items() if row["domain"] in CONCEPTS})
        result["paired_new_domain_holdout"] = {}
        for domain in CONCEPTS:
            rows = [row for row in cases.values() if row["domain"] == domain]
            result["paired_new_domain_holdout"][domain] = {
                "before_paired_adaptation": {**lexical(rows, controls),
                                             "impression_keyword_mentions": mention_audit(rows, controls)},
                "after_paired_adaptation": result["domains"][domain],
            }
    result["keyword_scope"] = "Presence in Impression only; terms are not clinically adjudicated or negation-aware."
    write_json(local_path(args.output), result)


if __name__ == "__main__":
    main()
