"""Rebuild three-domain evidence, transferring FLAIR plus selected secondary slices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time

import nibabel as nib
import numpy as np
import torch

from lesion_detector.io import sha256
from lesion_detector.model import load_detector
from report_pipeline.cache import adm_enhance, selected_slices
from report_pipeline.data import SEQUENCES, fingerprint, local_path, read_json, write_json
from report_pipeline.encoders import BiomedSemantics, DinoEncoder
from tools.prepare_slices import input_image


MANIFEST = "data/brain_mri_3domain/cases.jsonl"
CONFIG = "configs/evidence_mri_triple.json"
BLOCK_SIZE = 32 * 1024**2


def cases():
    return [json.loads(line) for line in local_path(MANIFEST).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def pixel_plane(array, z):
    return array[:, :, z].T[::-1, ::-1].astype(np.float32, copy=False)


def preprocess(raw):
    if (raw > 0).any():
        return input_image(raw, "mri_flair", None)[0]
    return np.zeros((224, 224), np.uint8)


def load_volume(path):
    return nib.as_closest_canonical(nib.load(path))


def save_npz(target, **data):
    partial = target.with_suffix(".partial.npz")
    np.savez_compressed(partial, **data)
    partial.replace(target)


def select(args):
    config = read_json(local_path(CONFIG))
    index = read_json(args.uploads / "parent_flair_index.json")
    source = args.uploads / "parent_flair.tar"
    rows = cases()
    identifiers = [row["case_id"] for row in rows]
    if set(index) != set(identifiers):
        raise ValueError("FLAIR archive index does not match the original cases")
    target = local_path(args.selections)
    target.mkdir(parents=True, exist_ok=True)
    base = local_path(config["biomedclip_dir"]) / "open_clip_pytorch_model.bin"
    checkpoint, encoder, heads = load_detector(local_path(config["localizer_checkpoint"]),
                                               torch.device(args.device), base)
    if checkpoint["input_profile"] != config["input_profile"]:
        raise ValueError("The original FLAIR localizer profile differs")
    remaining = [cid for cid in identifiers if not (target / f"{cid}.npz").is_file()]
    while remaining:
        completed = {int(path.name.split(".")[-1])
                     for path in (args.uploads / "progress").glob("parent_flair.tar.*")}
        ready = []
        for cid in remaining:
            offset, size = index[cid]
            start = offset // BLOCK_SIZE * BLOCK_SIZE
            if all(block in completed for block in range(start, offset + size, BLOCK_SIZE)):
                ready.append(cid)
        if not ready:
            time.sleep(5)
            continue
        with source.open("rb") as archive:
            for cid in ready:
                offset, size = index[cid]
                archive.seek(offset)
                compressed = archive.read(size)
                if len(compressed) != size:
                    raise ValueError(f"Incomplete FLAIR archive entry {cid}")
                with tempfile.NamedTemporaryFile(suffix=".nii.gz", dir=target) as scan:
                    scan.write(compressed)
                    scan.flush()
                    image = load_volume(scan.name)
                    array = np.asanyarray(image.dataobj)
                candidates = []
                for z in range(0, array.shape[2], config["slice_stride"]):
                    raw = pixel_plane(array, z)
                    if (raw > 0).any():
                        candidates.append((z, preprocess(raw)))
                chosen = selected_slices(candidates, (encoder, heads, checkpoint),
                                         config["top_k"], config["min_slice_gap"], args.localizer_batch)
                save_npz(target / f"{cid}.npz", z=np.asarray([z for _, z, _ in chosen]),
                         heat=np.asarray([heat for _, _, heat in chosen]), depth=np.asarray(array.shape[2]))
                remaining.remove(cid)
                print(f"Parent FLAIR selections {len(rows) - len(remaining)}/{len(rows)} {cid}", flush=True)
    selected = {}
    for cid in identifiers:
        with np.load(target / f"{cid}.npz", allow_pickle=False) as file:
            selected[cid] = file["z"].tolist()
    write_json(target / "selected_z.json", selected)


def case_slices(row, layers):
    volumes = {seq: load_volume(local_path(value)) for seq, value in row["volumes"].items()}
    reference = volumes["t2f"]
    for volume in volumes.values():
        if volume.shape != reference.shape or not np.allclose(volume.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Unaligned parent scan {row['case_id']}")
    memory = {seq: np.asanyarray(volume.dataobj) for seq, volume in volumes.items()}
    pixels = np.stack([[preprocess(pixel_plane(array, z)) for array in memory.values()] for z in layers])
    hashes = {seq: sha256(local_path(path)) for seq, path in row["volumes"].items()}
    return pixels, list(memory), hashes


def pack(args):
    layers = read_json(args.selection_index)
    rows = cases()
    if set(layers) != {row["case_id"] for row in rows}:
        raise ValueError("Selected slices do not match the original case list")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    partial = args.archive.with_suffix(".partial")
    image_hashes = {}
    with tarfile.open(partial, "w") as archive, ThreadPoolExecutor(max_workers=6) as executor:
        inputs = executor.map(case_slices, rows, (layers[row["case_id"]] for row in rows))
        for i, (row, (pixels, sequences, hashes)) in enumerate(zip(rows, inputs), 1):
            cid = row["case_id"]
            data = io.BytesIO()
            np.savez_compressed(data, pixels=pixels, sequences=sequences, z=layers[cid])
            size = data.tell()
            data.seek(0)
            member = tarfile.TarInfo(f"{cid}.npz")
            member.size = size
            archive.addfile(member, data)
            image_hashes[cid] = hashes
            if i % 50 == 0 or i == len(rows):
                print(f"Packed selected slices {i}/{len(rows)}", flush=True)
        payload = json.dumps(image_hashes).encode()
        info = tarfile.TarInfo("image_hashes.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    partial.replace(args.archive)
    print(f"{args.archive} {args.archive.stat().st_size} bytes", flush=True)


def encode(args):
    config = read_json(local_path(CONFIG))
    identity_bytes = (args.uploads / "official_parent_identity.json").read_bytes()
    identity = json.loads(identity_bytes)
    concepts = read_json(local_path(config["concept_file"]))["concepts"]
    if identity["config"] != config or identity["concepts"] != concepts:
        raise ValueError("Rebuild input identity differs from the original evidence")
    checkpoint = torch.load(local_path(config["localizer_checkpoint"]), map_location="cpu", weights_only=True)
    dino = DinoEncoder(config["dinov2_dir"], args.device, config["patch_grid"])
    classifier = BiomedSemantics(config["biomedclip_dir"], config["biomedbert_dir"], concepts, args.device)
    cache = local_path(args.output)
    cache.mkdir(parents=True, exist_ok=True)
    selected = local_path(args.selections)
    rows = cases()
    with tarfile.open(args.archive, "r:") as archive:
        with archive.extractfile("image_hashes.json") as stream:
            image_hashes = json.load(stream)
        for i, row in enumerate(rows, 1):
            cid = row["case_id"]
            target = cache / f"{cid}.npz"
            if target.is_file():
                continue
            with archive.extractfile(f"{cid}.npz") as stream:
                with np.load(io.BytesIO(stream.read()), allow_pickle=False) as result:
                    pixels, sequences, z = result["pixels"], result["sequences"].tolist(), result["z"]
            with np.load(selected / f"{cid}.npz", allow_pickle=False) as maps:
                if not np.array_equal(z, maps["z"]) or sequences != list(row["volumes"]):
                    raise ValueError(f"Cached slice order differs for {cid}")
                heatmaps, depth = maps["heat"], int(maps["depth"])
            originals, enhanced, positions = [], [], []
            grid = config["patch_grid"]
            for layer, heat, images in zip(z, heatmaps, pixels):
                for seq, image in zip(sequences, images):
                    originals.append(image)
                    enhanced.append(adm_enhance(image, heat, config["adm_gamma"], checkpoint["threshold"]))
                    sequence = [float(k == SEQUENCES[seq]) for k in range(len(SEQUENCES))]
                    positions.extend(sequence + [layer / max(1, depth - 1), (y + .5) / grid, (x + .5) / grid]
                                     for y in range(grid) for x in range(grid))
            visual = torch.cat([dino(enhanced[j:j + 4]).flatten(0, 1)
                                for j in range(0, len(enhanced), 4)]).cpu().numpy()
            semantic, scores = classifier(originals)
            case_identity = fingerprint({"evidence": identity, "images": image_hashes[cid]})
            save_npz(target, visual=visual, semantic=semantic.cpu().numpy(), scores=scores.cpu().numpy(),
                     positions=np.asarray(positions, dtype=np.float32), identity=np.asarray(case_identity))
            if i % 10 == 0 or i == len(rows):
                print(f"Rebuilt parent evidence {i}/{len(rows)}", flush=True)
    (cache / "identity.json").write_bytes(identity_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "pack", "encode"))
    parser.add_argument("--uploads", type=Path, default="/root/autodl-tmp/five_domain_upload")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--selection-index", type=Path)
    parser.add_argument("--selections", default="caches/five_domain_parent_selections")
    parser.add_argument("--output", default="caches/five_domain_parent_rebuilt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--localizer-batch", type=int, default=16)
    args = parser.parse_args()
    {"select": select, "pack": pack, "encode": encode}[args.stage](args)


if __name__ == "__main__":
    main()
