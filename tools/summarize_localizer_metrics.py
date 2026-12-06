"""Compute same-threshold per-domain metrics from an exported evaluation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from lesion_detector.data import SliceDataset
from lesion_detector.io import write_json
from lesion_detector.metrics import image_auc, pixel_ranking, region_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    dataset = SliceDataset(args.manifest)
    raw_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    domains = {row["id"]: row.get("domain", "unknown") for row in raw_rows if row["split"] == "test"}
    records = {row.id: row for row in dataset.rows["test"]}
    index = json.loads((args.evaluation / "maps_index.json").read_text(encoding="utf-8-sig"))
    grouped = defaultdict(lambda: {"score": [], "localizer": [], "mask": [], "roi": []})
    for item in index:
        row = records[item["id"]]
        sample = dataset.read(row)
        with np.load(args.evaluation / item["file"], allow_pickle=False) as payload:
            grouped[domains[item["id"]]]["score"].append(payload["score"])
            grouped[domains[item["id"]]]["localizer"].append(payload["localizer_score"])
        grouped[domains[item["id"]]]["mask"].append(sample.hard)
        grouped[domains[item["id"]]]["roi"].append(sample.roi)
    overall = json.loads((args.evaluation / "metrics.json").read_text(encoding="utf-8-sig"))
    thresholds = {
        "lesion_only": overall["lesion_only"]["full"]["threshold"],
        "with_foreground": overall["with_foreground"]["full"]["threshold"],
    }
    result = {}
    for domain, values in sorted(grouped.items()):
        result[domain] = {"test_slices": len(values["mask"])}
        for name, score_key in (("lesion_only", "localizer"), ("with_foreground", "score")):
            scores, masks, rois = values[score_key], values["mask"], values["roi"]
            result[domain][name] = {
                "image_auroc": image_auc(scores, masks),
                **pixel_ranking(scores, masks),
                "full": region_metrics(scores, masks, thresholds[name]),
                "roi": region_metrics(scores, masks, thresholds[name], rois),
            }
    write_json(args.evaluation / "per_domain_metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
