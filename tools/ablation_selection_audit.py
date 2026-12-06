"""Post-selection mask audit. Masks are never used to generate evidence."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from report_pipeline.data import local_path, load_report_cases, read_json, write_json
from tools.localizer_report_ablation import TAG, MANIFEST, read_rows
from tools.domain_report_pilot import align_volume


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    a = p.parse_args()
    roots = read_json(local_path("data/cloud_training_audit.json"))["source_roots"]
    audit = read_json(local_path(f"experiments/{TAG}/pixels/audit.json"))
    selection = {r["case_id"]: r for r in audit["cases"]}
    rows = [r for r in load_report_cases(MANIFEST) if r["split"] == "test"]
    sources = {}
    for folder in ("ISLES22", "WMH"):
        for r in read_rows(a.source / folder / "case_index.jsonl"):
            sources[r["case_id"]] = (a.source / r["mask"], a.source / r["images"]["DWI" if folder == "ISLES22" else "FLAIR"])

    def one(row):
        cid, domain = row["case_id"], row["domain"]
        if cid in sources:
            mask_path, ref_path = sources[cid]
        else:
            name = {"glioma": "GLI", "brain metastasis": "MET", "meningioma": "MEN"}[domain]
            base = Path(roots[name]) / "images" / cid
            mask_path, ref_path = base / f"{cid}-seg.nii.gz", base / f"{cid}-t2f.nii.gz"
        ref = nib.as_closest_canonical(nib.load(ref_path))
        mask, resampled = align_volume(nib.as_closest_canonical(nib.load(mask_path)), ref, 0)
        values = np.asanyarray(mask.dataobj)
        foreground = values == 1 if domain == "white matter hyperintensity" else values > 0
        counts = foreground.sum(axis=(0, 1))
        if len(counts) != selection[cid]["depth"]:
            raise ValueError(f"Mask depth differs from frozen selection in {cid}")
        result = {"case_id": cid, "domain": domain, "mask_resampled": resampled,
                  "ground_truth_lesion_present": bool(counts.sum())}
        for branch, key in (("uniform_raw", "uniform_z"), ("localized_raw", "localized_z")):
            z = selection[cid][key]
            result[branch] = {"z": z, "lesion_positive_slices": int(np.count_nonzero(counts[z])),
                              "fraction_total_lesion_voxels": float(counts[z].sum() / counts.sum()) if counts.sum() else None}
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        cases = list(pool.map(one, rows))
    result = {"cases": cases, "groups": {}, "mask_usage": "Post-hoc evaluation only; selection and input pixels were frozen first.",
              "scope": "Slice coverage, not pixel localization precision or whole-volume lesion recall."}
    groups = {"all": cases, **{domain: [r for r in cases if r["domain"] == domain] for domain in sorted({r["domain"] for r in cases})}}
    for group, values in groups.items():
        result["groups"][group] = {branch: {
            "count": len(values), "lesion_positive_cases": sum(r["ground_truth_lesion_present"] for r in values),
            "empty_mask_cases": sum(not r["ground_truth_lesion_present"] for r in values),
            "cases_with_any_lesion_slice": sum(r[branch]["lesion_positive_slices"] > 0 for r in values),
            "mean_positive_slices": float(np.mean([r[branch]["lesion_positive_slices"] for r in values])),
            "mean_fraction_total_lesion_voxels": float(np.mean([r[branch]["fraction_total_lesion_voxels"] for r in values if r["ground_truth_lesion_present"]]))}
            for branch in ("uniform_raw", "localized_raw")}
    write_json(local_path(f"results/{TAG}/selection_coverage.json"), result)
    print(result["groups"], flush=True)


if __name__ == "__main__":
    main()
