"""Cache ISLES/WMH evidence and assemble the five-domain report input cache."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from lesion_detector.io import sha256
from lesion_detector.model import load_detector
from report_pipeline.cache import selected_slices
from report_pipeline.data import fingerprint, load_report_cases, local_path, read_json, write_json
from report_pipeline.encoders import BiomedSemantics, DinoEncoder
from tools.domain_report_pilot import ENCODER, MODALITIES, PATCH_GRID, PROFILES, align_volume, axial
from tools.domain_report_pilot import encode_evidence, grayscale, scan


def save(path, arrays):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def cache_new(rows, output, device, localizer_batch):
    output.mkdir(parents=True, exist_ok=True)
    concepts = read_json(local_path("configs/concepts_mri.json"))["concepts"]
    dino = DinoEncoder("weights/dinov2", device, PATCH_GRID)
    classifier = BiomedSemantics("weights/biomedclip", "weights/biomedbert", concepts, device)
    for domain, sequences in MODALITIES.items():
        checkpoint_path = local_path(f"weights/domain_pilot/{domain}.pt")
        detector_rows = [row for row in rows if row.get("mri_domain") == domain]
        checkpoint, encoder, heads = load_detector(checkpoint_path, torch.device(device), local_path(ENCODER))
        if checkpoint["input_profile"] != PROFILES[domain]:
            raise ValueError(f"Unexpected localizer input profile for {domain}")
        for i, row in enumerate(detector_rows, 1):
            cid = row["case_id"]
            path = output / f"{cid}.npz"
            details = output / f"{cid}.json"
            if path.is_file() and details.is_file():
                continue
            if tuple(row["sequence_names"]) != sequences:
                raise ValueError(f"Unexpected MRI sequence order for {cid}")
            reference = scan(row["volumes"][sequences[0]])
            secondary, resampled = align_volume(scan(row["volumes"][sequences[1]]), reference, 1)
            arrays = [np.asanyarray(volume.dataobj) for volume in (reference, secondary)]
            candidates = [(z, grayscale(axial(arrays[0], z))) for z in range(reference.shape[2])
                          if np.any(arrays[0][:, :, z] > 0)]
            selected = [(z, heat) for _, z, heat in
                        selected_slices(candidates, (encoder, heads, checkpoint), 3, 3, localizer_batch)]
            features = encode_evidence(dino, classifier, domain, arrays, selected,
                                       float(checkpoint["threshold"]), True, diffusion_positions=True)
            save(path, features)
            write_json(details, {"case_id": cid, "selected_z": [z for z, _ in selected],
                                 "secondary_resampled": resampled, "reference_report_used": False})
            print(f"{domain} {i}/{len(detector_rows)} Cached {cid}: {len(features['visual'])} visual tokens",
                  flush=True)
        del encoder, heads


def merge(rows, manifest, old, new, output, checkpoint):
    expected = torch.load(checkpoint, map_location="cpu", weights_only=True)["cache_identity"]
    if sha256(old / "identity.json") != expected:
        raise ValueError("Three-domain cache identity differs from the original report checkpoint")
    absent = [row["case_id"] for row in rows
              if not ((new if "mri_domain" in row else old) / f"{row['case_id']}.npz").is_file()]
    if absent:
        raise FileNotFoundError(f"Missing {len(absent)} case caches: {absent[:5]}")
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "format": "adm-dino-biomedclip-five-domain-v1", "parent_cache_sha256": expected,
        "manifest_sha256": sha256(local_path(manifest)),
        "additional_position_slots": ["DWI", "ADC"],
        "new_domain_localizers": {domain: sha256(local_path(f"weights/domain_pilot/{domain}.pt"))
                                  for domain in MODALITIES},
        "new_domain_evidence": {"top_k": 3, "minimum_slice_gap": 3, "adm_gamma": .4, "patch_grid": PATCH_GRID},
    }
    for row in rows:
        added = "mri_domain" in row
        name = f"{row['case_id']}.npz"
        source = (new if added else old) / name
        with np.load(source, allow_pickle=False) as original:
            arrays = {key: original[key] for key in ("visual", "semantic", "scores", "positions")}
        shape = (len(arrays["visual"]), 10 if added else 8)
        if arrays["positions"].shape != shape or arrays["visual"].shape[1:] != (768,):
            raise ValueError(f"Unexpected cached visual evidence for {row['case_id']}")
        if arrays["semantic"].shape != (13, 512) or arrays["scores"].shape != (13,):
            raise ValueError(f"Unexpected cached semantic evidence for {row['case_id']}")
        if not all(np.isfinite(values).all() for values in arrays.values()):
            raise ValueError(f"Nonfinite evidence for {row['case_id']}")
        if not added:
            arrays["positions"] = np.pad(arrays["positions"], ((0, 0), (0, 2)))
        arrays["identity"] = np.asarray(fingerprint({"cache": identity, "source": sha256(source)}))
        save(output / name, arrays)
    write_json(output / "identity.json", identity)
    print(f"Merged five-domain evidence: {dict(Counter(row['split'] for row in rows))}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/brain_mri_5domain/cases.jsonl")
    parser.add_argument("--new-cache", default="caches/five_domain_new")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--localizer-batch", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--old-cache", default="caches/five_domain_parent_rebuilt")
    parser.add_argument("--output", default="caches/mri_5domain")
    parser.add_argument("--parent-adapter", default="weights/domain_pilot/decoder_adapter.pt")
    args = parser.parse_args()
    rows = load_report_cases(args.manifest)
    if args.merge:
        merge(rows, args.manifest, local_path(args.old_cache), local_path(args.new_cache),
              local_path(args.output), local_path(args.parent_adapter))
    else:
        if args.localizer_batch < 1:
            parser.error("--localizer-batch must be positive")
        cache_new(rows, local_path(args.new_cache), args.device, args.localizer_batch)


if __name__ == "__main__":
    main()
