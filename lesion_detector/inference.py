"""Shared inference and evaluation on the standardized 224 grid."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .data import GRID, SliceDataset
from .io import new_output, sha256, write_json
from .metrics import image_auc, pixel_ranking, region_metrics
from .model import load_detector
from .training import input_profile, runtime
from .views import fuse_views, image_views


@torch.inference_mode()
def score_image(image, encoder, heads, checkpoint):
    if image.shape != GRID or image.dtype != np.uint8:
        raise ValueError("Input must be a standardized 224x224 uint8 image")
    device = next(heads.parameters()).device
    crop, alpha = checkpoint["crop_size"], checkpoint["alpha"]
    features = encoder(image_views(image, crop).to(device))
    lesion, foreground, product = heads(features)
    maps = [fuse_views(x, alpha, crop).cpu().numpy() for x in (lesion, foreground, product)]
    localizer, foreground, score = maps
    if any(not np.isfinite(x).all() for x in maps) or (score > localizer + 2e-7).any():
        raise ValueError("Invalid lesion/foreground scores")
    return {
        "localizer_score": localizer,
        "foreground_score": foreground,
        "score": score,
        "prediction": score >= checkpoint["threshold"],
    }


def read_image(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as file:
            return file["image"]
    with Image.open(path) as file:
        return np.array(file.convert("L"))


def render(path, image, prediction, gt=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4 if gt is not None else 3, figsize=(11, 3.4), layout="constrained")
    titles = ["Input", "Anomaly score", "Prediction"] + (["Reference"] if gt is not None else [])
    for ax, title in zip(axes, titles):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    heat = axes[1].imshow(prediction["score"], cmap="inferno", vmin=0, vmax=1, alpha=.52)
    fig.colorbar(heat, ax=axes[1], fraction=.046)
    masks = [(axes[2], prediction["prediction"], "#ff5959")]
    if gt is not None:
        masks.append((axes[3], gt, "#6bf2a3"))
    for ax, mask, color in masks:
        if mask.any() and not mask.all():
            ax.contour(mask, levels=[.5], colors=[color], linewidths=1.2)
        elif mask.all():
            ax.axhspan(-.5, image.shape[0] - .5, color=color, alpha=.24)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def predict(image_path, checkpoint_path, output, device, weights_path=None, *, allow_download=False):
    image = read_image(Path(image_path))
    if image.shape != GRID or image.dtype != np.uint8:
        raise ValueError("Use the same 224x224 uint8 preprocessing as the checkpoint")
    checkpoint, encoder, heads = load_detector(
        checkpoint_path, runtime(device), weights_path, allow_download=allow_download
    )
    result = score_image(image, encoder, heads, checkpoint)
    output = new_output(output)
    np.savez_compressed(output / "prediction.npz", **result)
    render(output / "heatmap.png", image, result)
    print(f"Heatmap: {output / 'heatmap.png'}", flush=True)


def evaluate(manifest, checkpoint_path, output, device, weights_path=None, *, allow_download=False, export_maps=False):
    dataset = SliceDataset(manifest)
    checkpoint, encoder, heads = load_detector(
        checkpoint_path, runtime(device), weights_path, allow_download=allow_download
    )
    if sha256(dataset.manifest) != checkpoint["manifest_sha256"]:
        raise ValueError("Use the frozen test split from the training manifest")
    if input_profile(dataset.manifest) != checkpoint["input_profile"]:
        raise ValueError("Dataset preprocessing does not match the checkpoint")
    output = new_output(output)
    if export_maps:
        (output / "maps").mkdir()
    rows = dataset.rows["test"]
    maps, ungated, masks, rois, index = [], [], [], [], []
    for count, row in enumerate(rows):
        sample = dataset.read(row)
        result = score_image(sample.image, encoder, heads, checkpoint)
        maps.append(result["score"])
        ungated.append(result["localizer_score"])
        masks.append(sample.hard)
        rois.append(sample.roi)
        if export_maps:
            file = f"maps/{count:05d}.npz"
            np.savez_compressed(output / file, **result, gt=sample.hard)
            index.append({"id": row.id, "case_id": row.case_id, "file": file})
        if (count + 1) % 50 == 0:
            print(f"Test: {count + 1}/{len(rows)}", flush=True)

    metrics = {"test_slices": len(rows), "input_profile": checkpoint["input_profile"],
               "selection": checkpoint["selection"]}
    for key, scores, threshold in (
        ("lesion_only", ungated, checkpoint["lesion_threshold"]),
        ("with_foreground", maps, checkpoint["threshold"]),
    ):
        metrics[key] = {
            "image_auroc": image_auc(scores, masks),
            **pixel_ranking(scores, masks),
            "full": region_metrics(scores, masks, threshold),
            "roi": region_metrics(scores, masks, threshold, rois),
        }
    if index:
        write_json(output / "maps_index.json", index)
    positive = sorted((int(mask.sum()), i) for i, mask in enumerate(masks) if mask.any())
    negative = [i for i, mask in enumerate(masks) if not mask.any()]
    examples = ([("positive", positive[len(positive) // 2][1])] if positive else [])
    if negative:
        examples.append(("negative", negative[len(negative) // 2]))
    for name, i in examples:
        sample = dataset.read(rows[i])
        render(output / f"heatmap_{name}.png", sample.image,
               {"score": maps[i], "prediction": maps[i] >= checkpoint["threshold"]}, sample.hard)
    write_json(output / "metrics.json", metrics)
    print(f"Metrics: {output / 'metrics.json'}", flush=True)
    return metrics
