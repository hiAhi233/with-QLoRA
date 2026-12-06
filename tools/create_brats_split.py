"""Fix a K=32 BraTS slice list from an already published case partition."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .prepare_slices import export, load_volume


def subject(case):
    return case.rsplit("-", 1)[0]


def inspect(root, case):
    folder = root / case
    image_path = folder / f"{case}-t2f.nii.gz"
    mask_path = folder / f"{case}-seg.nii.gz"
    image = load_volume(image_path, root)
    mask = load_volume(mask_path, root, image)
    area = np.count_nonzero(np.asarray(image.dataobj) > 0, axis=(0, 1))
    tumor = np.count_nonzero(np.asarray(mask.dataobj) > 0, axis=(0, 1))
    z = np.arange(len(area))
    positive = z[(tumor > 0) & (area >= 1)]
    if not len(positive):
        return None
    at_distance = np.min(np.abs(z[:, None] - positive[None, :]), axis=1) >= 3
    negative = z[(tumor == 0) & (area >= .35 * area.max()) & at_distance]
    if not len(negative):
        return None
    return case, image_path, mask_path, positive, negative, int(positive[tumor[positive].argmax()])


def slice_row(case, z, phase, target):
    name, image, mask, *_ = case
    return {"id": f"{name}_z{z:04}", "case_id": subject(name), "split": phase,
            "label": target, "z": int(z), "image_nifti": str(image), "lesion_nifti": str(mask)}


def balanced_heldout(cases, phase, total, n_positive):
    # Sample evenly within each case. Negatives are matched roughly by axial position.
    pos, neg = [], []
    quotas = Counter()
    pending = n_positive
    while pending:
        for case in cases:
            if quotas[case[0]] < len(case[3]):
                quotas[case[0]] += 1
                pending -= 1
                if not pending:
                    break
        if pending and all(quotas[case[0]] == len(case[3]) for case in cases):
            raise ValueError(f"Not enough positive slices for {phase}")
    for case in cases:
        count = quotas[case[0]]
        if count:
            take = ((np.arange(count) + .5) * len(case[3]) / count).astype(int)
            pos.extend(slice_row(case, z, phase, 1) for z in case[3][take])
        neg.extend((case, int(z)) for z in case[4])
    counts = Counter()
    result = list(pos)
    for i in range(total - len(pos)):
        target_z = pos[i % len(pos)]["z"]
        idx = min(range(len(neg)), key=lambda k: (counts[neg[k][0][0]], abs(neg[k][1] - target_z)))
        case, z = neg.pop(idx)
        result.append(slice_row(case, z, phase, 0))
        counts[case[0]] += 1
    return result


def prepare(images, partition, output, seed, profile):
    images = images.resolve(strict=True)
    assigned = json.loads(partition.read_text(encoding="utf-8-sig"))
    rng = np.random.default_rng(seed)
    used = set()
    chosen = {}
    # Reserve official validation/test subject IDs before considering training.
    for phase, wanted in (("test", 32), ("val", 16), ("train", 32)):
        available = []
        for case in sorted(assigned[phase]):
            if subject(case) not in used:
                available.append(case)
                used.add(subject(case))
        found = []
        for item in rng.permutation(available):
            info = inspect(images, str(item))
            if info is not None:
                found.append(info)
            if len(found) == wanted:
                break
        if len(found) != wanted:
            raise ValueError(f"Only {len(found)} eligible {phase} cases, expected {wanted}")
        chosen[phase] = found
    train = [slice_row(case, case[5], "train", 1) for case in chosen["train"][:16]]
    for case, ref in zip(chosen["train"][16:], train[:16]):
        z = int(case[4][np.abs(case[4] - ref["z"]).argmin()])
        train.append(slice_row(case, z, "train", 0))
    rows = (train + balanced_heldout(chosen["val"], "val", 66, 40)
            + balanced_heldout(chosen["test"], "test", 189, 97))
    source = output.with_name(output.name + "_source.jsonl")
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    export(source, output, "mri_flair", profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--case-splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-profile", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    prepare(args.images, args.case_splits, args.output, args.seed, args.input_profile)


if __name__ == "__main__":
    main()
