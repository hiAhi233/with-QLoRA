"""Export fixed NIfTI slices; the input JSONL supplies case, split, label and z."""
import argparse
from itertools import groupby
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, label
import torch
from torch.nn import functional as F

from lesion_detector.data import GRID, SliceDataset
from lesion_detector.io import new_output, write_json

MODES = ("mri_flair", "ct_full", "ct_organ_bmad")


def load_volume(path, root, aligned_to=None):
    volume = nib.as_closest_canonical(nib.load(root / path))
    if len(volume.shape) != 3:
        raise ValueError(f"Expected a 3-D volume: {path}")
    if aligned_to is not None:
        if volume.shape != aligned_to.shape or not np.allclose(volume.affine, aligned_to.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Mask geometry does not match image: {path}")
    return volume


def plane(volume, z):
    return np.asarray(volume.dataobj[:, :, z]).T[::-1, ::-1]


def resize_gray(gray):
    return np.asarray(Image.fromarray(gray).resize(GRID, Image.Resampling.BILINEAR))


def input_image(raw, mode, anatomy):
    if not np.isfinite(raw).all():
        raise ValueError("Image contains nonfinite intensities")
    if mode == "mri_flair":
        visible = raw > 0
        if not visible.any():
            raise ValueError("FLAIR slice has no visible brain")
        low, high = np.percentile(raw[visible], [1, 99])
        scaled = np.zeros_like(raw, dtype=np.uint8)
        scaled[visible] = (np.clip((raw[visible] - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
        image = resize_gray(scaled)
        return image, binary_fill_holes(image > 6)

    if mode == "ct_full":
        hu = F.interpolate(torch.from_numpy(raw.copy()).float()[None, None], GRID,
                           mode="bilinear", align_corners=False, antialias=True)[0, 0].numpy()
        image = (np.clip((hu + 160) / 400, 0, 1) * 255).astype(np.uint8)
        regions, count = label(hu > -300)
        areas = np.bincount(regions.ravel())
        roi = binary_fill_holes(regions == (int(areas[1:].argmax()) + 1)) if count else np.ones(GRID, dtype=bool)
        return image, roi

    if anatomy is None or not anatomy.any():
        raise ValueError("Organ-masked CT requires visible anatomy on the selected slice")
    clipped = np.clip(raw, -200, 250)
    low, high = float(clipped.min()), float(clipped.max())
    if low == high:
        raise ValueError("Constant CT slice after windowing")
    gray = np.clip(np.floor((clipped - low) * (255 / (high - low))), 0, 255).astype(np.uint8)
    gray[~anatomy] = 0
    counts = np.bincount(gray.ravel(), minlength=256)
    counts[0] = 0
    if not counts.sum():
        raise ValueError("Organ mask removes all visible intensities")
    lut = np.floor(255 * np.cumsum(counts) / counts.sum()).astype(np.uint8)
    low_tones = (lut > 0) & (lut < 150)
    lut[low_tones] = np.floor(lut[low_tones] * .8 + 30).astype(np.uint8)
    image = resize_gray(lut[gray])
    return image, binary_fill_holes(image > 0)


def export(source, output, mode, profile):
    source = source.resolve(strict=True)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError("The input slice list is empty")
    output = new_output(output)
    (output / "slices").mkdir()
    converted = []
    torch.set_num_threads(1)
    # The list typically has consecutive slices from one scan, so reuse its volumes.
    for path, group in groupby(rows, key=lambda row: row["image_nifti"]):
        image_volume = load_volume(path, source.parent)
        masks = {}
        for row in group:
            z = row["z"]
            if type(z) is not int or not 0 <= z < image_volume.shape[2]:
                raise ValueError(f"Slice out of range: {row['id']}")
            gt_path = row.get("lesion_nifti")
            anatomy_paths = row.get("anatomy_nifti", [])
            if not isinstance(anatomy_paths, list):
                raise ValueError("anatomy_nifti must be a list of paths")
            for path in ([gt_path] if gt_path else []) + anatomy_paths:
                if path not in masks:
                    masks[path] = load_volume(path, source.parent, image_volume)
            raw = plane(image_volume, z).astype(np.float32, copy=False)
            gt = plane(masks[gt_path], z) > 0 if gt_path else np.zeros(raw.shape, dtype=bool)
            anatomy = np.logical_or.reduce([plane(masks[p], z) > 0 for p in anatomy_paths]) if anatomy_paths else None
            image, roi = input_image(raw, mode, anatomy)
            native = torch.from_numpy(gt.astype(np.float32))[None, None]
            hard = F.adaptive_max_pool2d(native, GRID)[0, 0].numpy() > 0
            soft = F.adaptive_avg_pool2d(native, GRID)[0, 0].numpy()
            if not image.any():
                raise ValueError(f"Empty standardized image: {row['id']}")
            if mode == "ct_organ_bmad" and gt.any() and not (gt & anatomy).any():
                raise ValueError(f"Independent anatomy masks erase the entire labelled lesion: {row['id']}")
            payload = {"image": image, "mask224": hard, "roi224": roi | hard, "soft224": soft}
            file = f"slices/{len(converted):06d}.npz"
            np.savez_compressed(output / file, **payload)
            converted.append({**{key: row[key] for key in ("id", "case_id", "split", "label", "z")}, "sample": file})
    manifest = output / "dataset.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in converted), encoding="utf-8")
    dataset = SliceDataset(manifest)
    for group in dataset.rows.values():
        for row in group:
            dataset.read(row)
    counts = {key: len(group) for key, group in dataset.rows.items()}
    write_json(output / "dataset_info.json", {"input_profile": profile, "mode": mode, "counts": counts})
    print(f"Prepared {counts}: {manifest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Fixed slice list JSONL with native volume paths")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--input-profile", required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.mode, args.input_profile)


if __name__ == "__main__":
    main()
