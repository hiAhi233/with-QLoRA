"""Predict heatmaps, select slices, enhance images and cache report evidence."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from lesion_detector.inference import score_image
from lesion_detector.io import sha256
from lesion_detector.model import load_detector
from lesion_detector.views import MEAN, SIZE, STD, fuse_views, view_boxes
from tools.prepare_slices import input_image, plane
from .data import SEQUENCES, fingerprint, local_path, patient_key, write_json
from .encoders import BiomedSemantics, DinoEncoder


def adm_enhance(image, heat, gamma, threshold):
    """I_adm = I * [gamma + (1-gamma) A], with normal/flat-map fallback."""
    if not 0 <= gamma <= 1:
        raise ValueError("ADM gamma must be in [0, 1]")
    lo, hi = float(heat.min()), float(heat.max())
    if hi < threshold or hi - lo < 1e-6:
        return image.copy()
    attention = np.clip((heat - lo) / (hi - lo), 0, 1)
    return np.rint(image * (gamma + (1 - gamma) * attention)).astype(np.uint8)


@torch.inference_mode()
def batched_score_maps(images, detector, batch_size):
    encoder, heads, checkpoint = detector
    device = next(heads.parameters()).device
    boxes = view_boxes(checkpoint["crop_size"])
    if checkpoint["alpha"] == 0:
        boxes = boxes[:1]
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        mono = torch.as_tensor(np.stack([image for _, image in batch]), device=device)[:, None].float() / 255
        views = [mono]
        for y0, x0, y1, x1 in boxes[1:]:
            views.append(torch.nn.functional.interpolate(mono[..., y0:y1, x0:x1], (SIZE, SIZE),
                         mode="bilinear", align_corners=False))
        pixels = torch.cat(views, dim=1).flatten(0, 1)[:, None].expand(-1, 3, -1, -1)
        pixels = (pixels - pixels.new_tensor(MEAN)[None, :, None, None]) / pixels.new_tensor(STD)[None, :, None, None]
        lesion, _, product = heads(encoder(pixels))
        lesion_maps, score_maps = [
            fuse_views(values.unflatten(0, (len(batch), len(boxes))), checkpoint["alpha"],
                       checkpoint["crop_size"]).cpu().numpy() for values in (lesion, product)]
        if not np.isfinite(score_maps).all() or (score_maps > lesion_maps + 2e-7).any():
            raise ValueError("Invalid batched lesion/foreground scores")
        yield from zip((z for z, _ in batch), score_maps)


def selected_slices(images, detector, top_k, min_gap, batch_size=1):
    scored = []
    maps = (batched_score_maps(images, detector, batch_size) if batch_size > 1 else
            ((z, score_image(image, *detector)["score"]) for z, image in images))
    for z, heat in maps:
        top = max(1, heat.size // 100)
        score = float(np.sort(heat.ravel())[-top:].mean())
        scored.append((score, z, heat))
    selected = []
    for candidate in sorted(scored, key=lambda r: (-r[0], r[1])):
        if all(abs(candidate[1] - other[1]) >= min_gap for other in selected):
            selected.append(candidate)
        if len(selected) == top_k:
            break
    if not selected:
        raise ValueError("No nonempty candidate slices")
    return sorted(selected, key=lambda r: r[1])


def build_cache(cases, config, concepts, output, device, localizer_batch=1):
    output = local_path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = local_path(config["localizer_checkpoint"])
    base = local_path(config["biomedclip_dir"]) / "open_clip_pytorch_model.bin"
    ckpt, encoder, heads = load_detector(checkpoint, torch.device(device), base)
    split_file = checkpoint.parent / "localizer_splits.jsonl"
    exposure = {"status": "unknown", "checkpoint": config["localizer_checkpoint"]}
    if split_file.exists():
        localizer_rows = [json.loads(s) for s in split_file.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        localizer_patients = {split: {patient_key(r["case_id"]) for r in localizer_rows if r["split"] == split}
                              for split in ("train", "val")}
        exposure = {"status": "audited", "checkpoint": config["localizer_checkpoint"], "overlap": {}}
        for split in ("train", "val", "test"):
            patients = {patient_key(r.get("patient_id", r["case_id"])) for r in cases if r["split"] == split}
            exposure["overlap"][split] = {
                "localizer_training": sorted(patients & localizer_patients["train"]),
                "localizer_selection": sorted(patients & localizer_patients["val"])}
        if (any(exposure["overlap"]["val"][k] for k in ("localizer_training", "localizer_selection"))
                or any(exposure["overlap"]["test"][k] for k in ("localizer_training", "localizer_selection"))):
            print("Localizer overlaps report val/test patients; see localizer_exposure.json before reporting generalization.", flush=True)
            if config.get("strict_exposure", False):
                raise ValueError("Strict exposure audit failed: localizer overlaps report validation/test patients")
    elif config.get("strict_exposure", False):
        raise ValueError("Strict exposure audit requires localizer_splits.jsonl beside the checkpoint")
    write_json(output / "localizer_exposure.json", exposure)
    expected = config["input_profile"]
    if ckpt["input_profile"] != expected:
        raise ValueError(f"Localizer input profile mismatch: {ckpt['input_profile']} versus {expected}")
    if not 1 <= config["top_k"] <= 32 or config["slice_stride"] < 1:
        raise ValueError("Invalid top_k or slice_stride")
    # The localizer validates its own weight hash. Cache identity covers all encoders.
    model_hashes = {}
    for directory in (config["dinov2_dir"], config["biomedclip_dir"], config["biomedbert_dir"]):
        for path in sorted(local_path(directory).rglob("*")):
            if path.is_file() and path.suffix in (".json", ".bin", ".safetensors", ".txt"):
                model_hashes[str(path.relative_to(local_path(".")))] = sha256(path)
    identity = {"format": "adm-dino-biomedclip-v1", "config": config, "concepts": concepts,
                "checkpoint_sha256": sha256(checkpoint), "models": model_hashes}
    meta = output / "identity.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != identity:
        raise ValueError("Existing cache has a different identity. Select a new cache directory.")
    write_json(meta, identity)
    classifier = BiomedSemantics(config["biomedclip_dir"], config["biomedbert_dir"], concepts, device)
    dino = DinoEncoder(config["dinov2_dir"], device, config["patch_grid"])
    for row in cases:
        target = output / f"{row['case_id']}.npz"
        image_identity = {seq: sha256(local_path(value)) for seq, value in row["volumes"].items()}
        case_identity = fingerprint({"evidence": identity, "images": image_identity})
        if target.exists():
            with np.load(target, allow_pickle=False) as stored:
                if str(stored["identity"]) != case_identity:
                    raise ValueError(f"Stale cache: {target.name}")
            continue
        volumes = {seq: nib.as_closest_canonical(nib.load(local_path(value)))
                   for seq, value in row["volumes"].items()}
        reference = volumes["t2f" if row["modality"] == "MRI" else "ct"]
        if len(reference.shape) != 3:
            raise ValueError("Only 3-D NIfTI volumes are supported")
        for volume in volumes.values():
            if volume.shape != reference.shape or not np.allclose(volume.affine, reference.affine, atol=1e-4, rtol=0):
                raise ValueError(f"Sequences are not aligned: {row['case_id']}")
        mode = "mri_flair" if row["modality"] == "MRI" else "ct_full"
        if mode == "mri_flair" and "flair" not in expected:
            raise ValueError("MRI requires a FLAIR-trained localizer profile")
        if mode == "ct_full" and expected != "ct_full":
            raise ValueError("CT requires a localizer trained on the ct_full preprocessing profile")
        # Reading a plane from a gzip-backed NIfTI can re-decompress the
        # volume on every iteration. Decode the reference once per scan.
        reference_array = np.asanyarray(reference.dataobj)
        candidates = []
        for z in range(0, reference.shape[2], config["slice_stride"]):
            raw = reference_array[:, :, z].T[::-1, ::-1].astype(np.float32, copy=False)
            if mode == "mri_flair" and not (raw > 0).any():
                continue
            candidates.append((z, input_image(raw, mode, None)[0]))
        chosen = selected_slices(candidates, (encoder, heads, ckpt), config["top_k"],
                                 config["min_slice_gap"], localizer_batch)
        originals, enhanced, positions = [], [], []
        for _, z, heat in chosen:
            for seq, volume in volumes.items():
                raw = (reference_array[:, :, z].T[::-1, ::-1] if volume is reference
                       else plane(volume, z)).astype(np.float32, copy=False)
                if mode == "mri_flair" and not (raw > 0).any():
                    image = np.zeros((224, 224), dtype=np.uint8)
                else:
                    image = input_image(raw, mode, None)[0]
                originals.append(image)
                enhanced.append(adm_enhance(image, heat, config["adm_gamma"], ckpt["threshold"]))
                z_normalized = z / max(1, reference.shape[2] - 1)
                for y in range(config["patch_grid"]):
                    for x in range(config["patch_grid"]):
                        onehot = [float(i == SEQUENCES[seq]) for i in range(len(SEQUENCES))]
                        positions.append(onehot + [z_normalized, (y + .5) / config["patch_grid"],
                                                  (x + .5) / config["patch_grid"]])
        visual = torch.cat([dino(enhanced[i:i + 4]).flatten(0, 1)
                            for i in range(0, len(enhanced), 4)]).cpu().numpy()
        semantic, scores = classifier(originals)
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, visual=visual, semantic=semantic.cpu().numpy(), scores=scores.cpu().numpy(),
                            positions=np.asarray(positions, dtype=np.float32), identity=np.array(case_identity))
        tmp.replace(target)
        write_json(output / f"{row['case_id']}.json", {
            "case_id": row["case_id"], "selected_z": [z for _, z, _ in chosen],
            "visual_tokens": len(visual), "concept_scores": {
                c["id"]: float(s) for c, s in zip(concepts, scores.cpu())},
            "score_type": "uncalibrated_positive_negative_prompt_similarity", "reference_report_used": False})
        print(f"Cached {row['case_id']}: {len(visual)} visual + {len(concepts)} semantic tokens", flush=True)
