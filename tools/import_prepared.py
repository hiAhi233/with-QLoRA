"""Copy a previously prepared split into a standalone JSONL dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from lesion_detector.data import SliceDataset
from lesion_detector.io import new_output, write_json


def import_split(source, output, profile, strip_visit_suffix):
    source = source.resolve(strict=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    support = json.loads((source / "support_manifest.json").read_text(encoding="utf-8-sig"))
    train = {row["file"] for row in support["samples"]}
    rows = [row for row in manifest["index"] if row["split"] != "train" or row["file"] in train]
    if len(train) != len(support["samples"]) or {row["file"] for row in rows if row["split"] == "train"} != train:
        raise ValueError("The original support list does not match the original training split")

    output = new_output(output)
    slices = output / "slices"
    slices.mkdir()
    records = []
    fallback = 0
    torch.set_num_threads(1)
    for row in rows:
        filename = Path(row["file"])
        if filename.name != row["file"] or filename.suffix.lower() != ".npz":
            raise ValueError(f"Unexpected original sample filename: {filename}")
        with np.load(source / filename, allow_pickle=False) as sample:
            image = sample["image"]
            if image.dtype != np.uint8:
                if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                    raise ValueError(f"Invalid original image: {filename}")
                image = (image * 255).astype(np.uint8)
            hard = sample["mask224"].astype(bool)
            arrays = {"image": image, "mask224": hard, "roi224": sample["roi224"].astype(bool)}
        if row["split"] == "train" and row["label"]:
            old_mask = row.get("source_mask")
            native = source / Path(old_mask).name if old_mask else None
            if native and native.is_file():
                with Image.open(native) as image:
                    original = torch.from_numpy((np.asarray(image.convert("L")) > 0).astype(np.float32))
                source_hard = F.adaptive_max_pool2d(original[None, None], (224, 224))[0, 0].numpy() > 0
                if not np.array_equal(source_hard, hard):
                    raise ValueError(f"Native mask does not agree with stored hard mask: {filename}")
                arrays["soft224"] = F.adaptive_avg_pool2d(original[None, None], (224, 224))[0, 0].numpy()
            else:
                arrays["soft224"] = hard.astype(np.float32)
                fallback += 1
        np.savez_compressed(slices / filename, **arrays)
        case = row["case"].rsplit("-", 1)[0] if strip_visit_suffix else row["case"]
        records.append({"id": filename.stem, "case_id": case, "split": row["split"], "label": row["label"],
                        "sample": f"slices/{filename.name}", "source_case": row["case"], "z": row.get("z")})

    out_manifest = output / "dataset.jsonl"
    out_manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    dataset = SliceDataset(out_manifest)
    for group in dataset.rows.values():
        for row in group:
            dataset.read(row)
    counts = {split: {"negative": sum(row.label == 0 for row in group),
                      "positive": sum(row.label == 1 for row in group)}
              for split, group in dataset.rows.items()}
    write_json(output / "dataset_info.json", {"input_profile": profile, "counts": counts,
                                              "hard_as_soft_training_positives": fallback})
    print(f"{out_manifest}: {counts}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing earlier data manifests and NPZ files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-profile", required=True)
    parser.add_argument("--strip-visit-suffix", action="store_true", help="Group BraTS scans by subject instead of visit")
    args = parser.parse_args()
    import_split(args.source, args.output, args.input_profile, args.strip_visit_suffix)


if __name__ == "__main__":
    main()
