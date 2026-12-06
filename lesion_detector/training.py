"""Few-shot training with fixed features and validation-only selection."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import label as connected_components
import torch

from .data import CONNECTIVITY, SliceDataset
from .io import cpu_state, new_output, save_checkpoint, sha256, write_json
from .losses import reference_loss, lesion_loss, foreground_loss
from .metrics import image_auc, pixel_ranking, region_metrics
from .model import backbone_weights, FrozenEncoder, LesionHead, DetectorHeads, FORMAT, MODEL_ID, MODEL_REVISION
from .selection import choose_reference, choose_lesion, choose_foreground
from .views import combine_views, fuse_views, image_views, view_boxes


def input_profile(manifest):
    meta = Path(manifest).parent / "dataset_info.json"
    if meta.is_file():
        value = json.loads(meta.read_text(encoding="utf-8-sig"))["input_profile"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("input_profile must be a nonempty string")
        return value
    return "standardized_gray224"


def runtime(device):
    device = torch.device(device)
    if device.type not in ("cuda", "cpu") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose an available CUDA device or --device cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cudnn.benchmark = False
    return device


def check_config(config):
    positive_ints = ("reference_steps", "lesion_steps", "foreground_steps", "validate_every",
                     "support_normal", "support_abnormal", "batch_size")
    if any(type(config[k]) is not int or config[k] < 1 for k in positive_ints):
        raise ValueError("Support counts, steps, interval and batch size must be positive integers")
    if config["batch_size"] % 2:
        raise ValueError("Batch size must be even for balanced support sampling")
    if any(config[k] <= 0 for k in ("lesion_lr", "foreground_lr", "grad_clip")):
        raise ValueError("Learning rates and gradient clipping must be positive")
    if config["weight_decay"] < 0:
        raise ValueError("Weight decay cannot be negative")
    if any(not 0 <= config[k] <= 1 for k in ("max_normal_fp", "dice_tolerance", "recall_tolerance",
                                            "normal_fp_tolerance", "min_pixel_auc_gain")):
        raise ValueError("Validation limits must be in [0, 1]")
    if not config["zoom_weights"] or any(not 0 <= alpha <= 1 for alpha in config["zoom_weights"]):
        raise ValueError("Zoom weights must be nonempty and in [0, 1]")
    view_boxes(config["crop_size"])


def prepare_features(dataset, encoder, device, crop):
    train_rows = dataset.rows["train"]
    examples = [dataset.read(row) for row in train_rows]
    targets = [item.targets() for item in examples]
    support = torch.stack([
        encoder(image_views(item.image, crop, global_only=True).to(device))[0]
        for item in examples
    ])
    target = {key: torch.stack([t[key] for t in targets]).to(device) for key in targets[0]}
    cached_validation = []
    masks, rois = [], []
    for row in dataset.rows["val"]:
        item = dataset.read(row)
        masks.append(item.hard)
        rois.append(item.roi)
        cached_validation.append(encoder(image_views(item.image, crop).to(device)).cpu())
    labels = {row.label for row in dataset.rows["val"]}
    small = False
    for mask in masks:
        components, count = connected_components(mask, CONNECTIVITY)
        if count and np.any(np.bincount(components.ravel())[1:] <= .01 * mask.size):
            small = True
            break
    if labels != {0, 1} or not small:
        raise ValueError("Validation requires negative slices and at least one labelled small lesion")
    return support, target, cached_validation, masks, rois


def fit_phase(name, module, phase_steps, lr, features, target, rows, objective, select, config, output):
    optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=config["weight_decay"])
    rng = np.random.default_rng(config["seed"])
    indices = {label: np.array([i for i, row in enumerate(rows) if row.label == label]) for label in (0, 1)}
    half = config["batch_size"] // 2
    order = (0, 1) if name == "foreground" else (1, 0)
    best = None
    history = []
    access = np.zeros(len(rows), dtype=np.int64)
    for step in range(1, phase_steps + 1):
        module.train()
        selected = np.concatenate([rng.choice(indices[label], half) for label in order])
        np.add.at(access, selected, 1)
        selected = torch.as_tensor(selected, device=features.device)
        if name == "reference":
            positive, negative = selected.split(half)
            loss = objective(module(features[positive]), {k: v[positive] for k, v in target.items()})
            loss = loss + .25 * objective(module(features[negative]), {k: v[negative] for k, v in target.items()})
        else:
            loss = objective(module(features[selected]), {k: value[selected] for k, value in target.items()})
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: invalid loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), config["grad_clip"])
        optimizer.step()
        if step % config["validate_every"] == 0 or step == phase_steps:
            module.eval()
            with torch.no_grad():
                candidate = select(module)
            record = {"step": step, "loss": float(loss.detach()), **candidate}
            history.append(record)
            if best is None or record["key"] > best["key"]:
                best = {**record, "weights": cpu_state(module)}
            write_json(output / f"{name}_history.json", history)
            print(f"{name} {step}/{phase_steps} validation key {candidate['key']}", flush=True)
    return best, dict(zip((row.id for row in rows), access.tolist()))


def summarize(result):
    return {key: value for key, value in result.items() if key != "weights"}


def train(manifest, config, output, device, weights_path=None, *, allow_download=False):
    check_config(config)
    device = runtime(device)
    dataset = SliceDataset(manifest)
    dataset.require_support(config["support_normal"], config["support_abnormal"])
    weights = backbone_weights(weights_path, allow_download=allow_download)
    weight_sha = sha256(weights)
    output = new_output(output)
    started = time.monotonic()
    manifest_sha = sha256(dataset.manifest)
    profile = input_profile(dataset.manifest)
    write_json(output / "resolved_config.json", {
        **config, "device": str(device), "input_profile": profile, "manifest_sha256": manifest_sha,
        "backbone_sha256": weight_sha, "torch": str(torch.__version__),
        "counts": {split: len(rows) for split, rows in dataset.rows.items()},
    })
    write_json(output / "status.json", {"status": "running"})
    encoder = FrozenEncoder(weights).to(device)
    crop = config["crop_size"]
    features, targets, validation, masks, rois = prepare_features(dataset, encoder, device, crop)
    del encoder
    print(f"Cached {len(features)} support images and {len(validation)} validation images", flush=True)

    def run_phase(name, module, steps, lr, objective, select):
        return fit_phase(name, module, steps, lr, features, targets, dataset.rows["train"],
                         objective, select, config, output)

    def reference_score(head):
        inputs = torch.stack([views[0] for views in validation])
        scores = np.concatenate([head(batch.to(device)).sigmoid().cpu().numpy() for batch in inputs.split(16)])
        return {"key": (pixel_ranking(scores, masks, rois)["pixel_ap"],)}

    torch.manual_seed(config["seed"])
    reference = LesionHead().to(device)
    reference_best, reference_access = run_phase(
        "reference", reference, config["reference_steps"], config["lesion_lr"], reference_loss, reference_score
    )
    reference.load_state_dict(reference_best["weights"])
    reference.eval()
    with torch.no_grad():
        reference_maps = [reference(views.to(device)).sigmoid()[0].cpu().numpy() for views in validation]
    reference_stats = choose_reference(reference_maps, masks, rois, config["max_normal_fp"])
    save_checkpoint(output / "reference_head.pt", {"weights": reference_best["weights"],
                                                    "step": reference_best["step"], "validation": reference_stats})
    del reference

    def lesion_score(head):
        pairs = [combine_views(head(views.to(device)).sigmoid(), crop) for views in validation]
        global_maps = np.stack([pair[0].cpu().numpy() for pair in pairs])
        local_maps = np.stack([pair[1].cpu().numpy() for pair in pairs])
        return choose_lesion(global_maps, local_maps, masks, rois, reference_stats, config)

    torch.manual_seed(config["seed"])
    lesion_best, lesion_access = run_phase(
        "lesion", LesionHead().to(device), config["lesion_steps"], config["lesion_lr"], lesion_loss, lesion_score
    )
    torch.manual_seed(config["seed"])
    heads = DetectorHeads(lesion_best["weights"]).to(device).eval()
    alpha = lesion_best["alpha"]
    original_threshold = lesion_best["threshold"]
    with torch.no_grad():
        original = [fuse_views(heads.lesion(views.to(device)).sigmoid(), alpha, crop).cpu().numpy()
                    for views in validation]
    anchor = {
        "threshold": original_threshold,
        "ranking": {"image_auroc": image_auc(original, masks), **pixel_ranking(original, masks)},
        "roi": region_metrics(original, masks, original_threshold, rois),
    }

    def foreground_score(head):
        maps = []
        for views in validation:
            views = views.to(device)
            product = heads.lesion(views).sigmoid() * head(views).sigmoid()
            maps.append(fuse_views(product, alpha, crop).cpu().numpy())
        return choose_foreground(maps, masks, rois, anchor, config)

    foreground_best, foreground_access = run_phase(
        "foreground", heads.foreground, config["foreground_steps"], config["foreground_lr"],
        foreground_loss, foreground_score
    )
    if any(param.requires_grad or param.grad is not None for param in heads.lesion.parameters()):
        raise AssertionError("The lesion head must stay frozen")
    if any(not torch.equal(value, lesion_best["weights"][key]) for key, value in cpu_state(heads.lesion).items()):
        raise AssertionError("The lesion head changed during foreground training")
    selection = {
        "source": "validation",
        "reference": summarize(reference_best),
        "reference_operating_point": reference_stats,
        "lesion": summarize(lesion_best),
        "foreground": summarize(foreground_best),
        "foreground_baseline": anchor,
    }
    checkpoint = {
        "format": FORMAT,
        "lesion": lesion_best["weights"],
        "foreground": foreground_best["weights"],
        "backbone_id": MODEL_ID,
        "backbone_revision": MODEL_REVISION,
        "backbone_sha256": weight_sha,
        "input_profile": profile,
        "manifest_sha256": manifest_sha,
        "crop_size": crop,
        "alpha": alpha,
        "lesion_threshold": original_threshold,
        "threshold": foreground_best["threshold"],
        "selection": selection,
    }
    write_json(output / "selection.json", selection)
    write_json(output / "training_access.json", {"reference": reference_access,
                                                "lesion": lesion_access, "foreground": foreground_access})
    save_checkpoint(output / "checkpoint_selected.pt", checkpoint)
    write_json(output / "status.json", {"status": "complete", "seconds": time.monotonic() - started})
    print(f"Saved: {output / 'checkpoint_selected.pt'}", flush=True)
