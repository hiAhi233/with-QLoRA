"""Cache and compare two evidence inputs for ISLES22 and WMH report generation."""
import argparse
import itertools
import json
from statistics import mean

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import torch

from lesion_detector.model import load_detector
from report_pipeline.cache import adm_enhance, selected_slices
from report_pipeline.data import EvidenceDataset, SEQUENCES, collate_evidence, local_path, read_json, write_json
from report_pipeline.encoders import BiomedSemantics, DinoEncoder
from report_pipeline.model import ReportModel, autocast_context, load_decoder
from tools.prepare_slices import input_image


PROFILES = {
    "isles": "isles22_dwi_axial_p01_p99_target_nonzero_v1",
    "wmh": "wmh_flair_axial_p01_p99_target_label1_ignore_label2_v1",
}
MODALITIES = {"isles": ("DWI", "ADC"), "wmh": ("FLAIR", "T1")}
BRANCHES = ("raw", "localized")
PATCH_GRID = 3
MANIFEST = "data/domain_pilot/cases.jsonl"
CHECKPOINT = "weights/domain_pilot/decoder_adapter.pt"
ENCODER = "weights/biomedclip/open_clip_pytorch_model.bin"


def scan(path):
    volume = nib.as_closest_canonical(nib.load(local_path(path)))
    if len(volume.shape) != 3:
        raise ValueError(f"Expected a 3-D image: {path}")
    return volume


def align_volume(volume, reference, order):
    if volume.shape == reference.shape and np.allclose(volume.affine, reference.affine, atol=1e-4, rtol=0):
        return volume, False
    # This pilot only permits small header/grid discrepancies in the supplied
    # paired sequences. It does not estimate an inter-sequence registration.
    corners = np.array(list(itertools.product(*[(0, n - 1) for n in reference.shape])))
    warp = np.linalg.solve(volume.affine, reference.affine)
    error = np.max(np.abs(nib.affines.apply_affine(warp, corners) - corners))
    if volume.shape != reference.shape or error > 2:
        raise ValueError(f"Input grids require registration: {volume.shape}, {reference.shape}, offset={error}")
    return resample_from_to(volume, reference, order=order, mode="nearest"), True


def axial(volume, z):
    return volume[:, :, z].T[::-1, ::-1].astype(np.float32, copy=False)


def grayscale(raw):
    return input_image(raw, "mri_flair", None)[0] if np.any(raw > 0) else np.zeros((224, 224), np.uint8)


def encode_evidence(dino, classifier, domain, arrays, selected, threshold, enhance, diffusion_positions=False):
    raw_images, dino_images, positions = [], [], []
    depth = arrays[0].shape[2]
    for z, heat in selected:
        for sequence, array in zip(MODALITIES[domain], arrays):
            image = grayscale(axial(array, z))
            raw_images.append(image)
            dino_images.append(adm_enhance(image, heat, .4, threshold) if enhance else image)
            known = {"FLAIR": "t2f", "T1": "t1n"}.get(sequence)
            type_id = [float(SEQUENCES.get(known) == k) for k in range(len(SEQUENCES))]
            diffusion = [float(sequence == name) for name in ("DWI", "ADC")] if diffusion_positions else []
            positions.extend(type_id + [z / max(depth - 1, 1), (y + .5) / PATCH_GRID, (x + .5) / PATCH_GRID] + diffusion
                             for y in range(PATCH_GRID) for x in range(PATCH_GRID))
    with torch.inference_mode():
        visual = torch.cat([dino(dino_images[i:i + 4]).flatten(0, 1)
                            for i in range(0, len(dino_images), 4)]).cpu().numpy()
        semantic, scores = classifier(raw_images)
    return {"visual": visual, "positions": np.asarray(positions, dtype=np.float32),
            "semantic": semantic.cpu().numpy(), "scores": scores.cpu().numpy()}


def coverage(reference, row, slices):
    mask, resampled = align_volume(scan(row["mask"]), reference, 0)
    labels = np.asanyarray(mask.dataobj)
    foreground = labels == 1 if row["domain"] == "wmh" else labels > 0
    per_slice = foreground.sum(axis=(0, 1))
    if not per_slice.sum():
        raise ValueError(f"No evaluable lesion voxels in {row['case_id']}")
    selected_counts = [int(per_slice[z]) for z in slices]
    return {"selected_positive_slices": sum(value > 0 for value in selected_counts),
            "voxel_coverage": float(sum(selected_counts) / per_slice.sum()),
            "selected_lesion_voxels": selected_counts, "mask_resampled": resampled}


def cache_cases(rows, output, device):
    concepts = read_json(local_path("configs/concepts_mri.json"))["concepts"]
    dino = DinoEncoder("weights/dinov2", device, PATCH_GRID)
    classifier = BiomedSemantics("weights/biomedclip", "weights/biomedbert", concepts, device)
    for domain in MODALITIES:
        checkpoint, encoder, heads = load_detector(local_path(f"weights/domain_pilot/{domain}.pt"),
                                                   torch.device(device), local_path(ENCODER))
        if checkpoint["input_profile"] != PROFILES[domain]:
            raise ValueError(f"Wrong localization checkpoint for {domain}")
        for row in (item for item in rows if item["domain"] == domain):
            cid = row["case_id"]
            sequences = MODALITIES[domain]
            reference = scan(row["volumes"][sequences[0]])
            secondary, resampled = align_volume(scan(row["volumes"][sequences[1]]), reference, 1)
            arrays = [np.asanyarray(item.dataobj) for item in (reference, secondary)]
            visible = [z for z in range(reference.shape[2]) if np.any(arrays[0][:, :, z] > 0)]
            if len(visible) < 3:
                raise ValueError(f"Insufficient visible slices in {cid}")
            rank = np.round(np.asarray([.25, .50, .75]) * (len(visible) - 1)).astype(int)
            raw = [(visible[i], None) for i in rank]
            candidates = [(z, grayscale(axial(arrays[0], z))) for z in visible]
            selected = [(z, heat) for _, z, heat in
                        selected_slices(candidates, (encoder, heads, checkpoint), 3, 3)]
            if len(selected) != 3:
                raise ValueError(f"Localizer returned fewer than 3 slices in {cid}")
            threshold = float(checkpoint["threshold"])
            details = {"case_id": cid, "domain": domain, "input_sequences": sequences,
                       "secondary_resampled": resampled, "threshold": threshold}
            for name, slices in zip(BRANCHES, (raw, selected)):
                selected_indices = [z for z, _ in slices]
                features = encode_evidence(dino, classifier, domain, arrays, slices, threshold, name == "localized")
                path = output / f"{cid}.{name}.npz"
                temporary = path.with_suffix(".partial.npz")
                np.savez_compressed(temporary, **features)
                temporary.replace(path)
                details[name] = {"selected_z": selected_indices, "visual_tokens": int(len(features["visual"])),
                                 "adm_slices": sum(heat is not None and float(heat.max()) >= threshold
                                                   and float(heat.max() - heat.min()) >= 1e-6 for _, heat in slices)}
            # Ground truth is opened only after both evidence streams are complete.
            for name in BRANCHES:
                details[name].update(coverage(reference, row, details[name]["selected_z"]))
            write_json(output / f"{cid}.json", details)
            print(f"Cached {domain} {cid}: {details['raw']['selected_z']} vs {details['localized']['selected_z']}",
                  flush=True)
        del encoder, heads


def summarize(rows):
    from nltk.translate.bleu_score import corpus_bleu
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    report = {}
    for domain in MODALITIES:
        group = [item for item in rows if item["domain"] == domain]
        domain_summary = {"cases": len(group), "source_report_split": group[0]["original_report_split"]}
        for name in BRANCHES:
            refs = [row["reference"] for row in group]
            preds = [row["predictions"][name] for row in group]
            coverage = [row["selection"][name] for row in group]
            domain_summary[name] = {
                "cases_with_lesion_slice": sum(item["selected_positive_slices"] > 0 for item in coverage),
                "mean_lesion_voxel_coverage_in_selected_slices": mean(item["voxel_coverage"] for item in coverage),
                "sum_adm_applied_slices": sum(item["adm_slices"] for item in coverage),
                "rouge_l": mean(scorer.score(a, b)["rougeL"].fmeasure for a, b in zip(refs, preds)),
                "bleu_4": corpus_bleu([[r.lower().split()] for r in refs], [p.lower().split() for p in preds]),
                "outputs": len(preds),
            }
        report[domain] = domain_summary
    return report


def generate(rows, cache, output, device):
    state = torch.load(local_path(CHECKPOINT), map_location="cpu", weights_only=True)
    if state["stage"] != "joint" or state["config"].get("section_instructions"):
        raise ValueError("Expected the original whole-report joint checkpoint")
    config = state["config"]
    lm, tokenizer = load_decoder(config, device)
    model = ReportModel(lm, tokenizer, config)
    model.restore_adapter(state["adapter"])
    cases = [{"case_id": f"{row['case_id']}.{name}",
              "modality": "brain MRI (" + " and ".join(MODALITIES[row["domain"]]) + ")"}
             for row in rows for name in BRANCHES]
    dataset = EvidenceDataset(cases, cache, tokenizer, config["instruction"], config["max_report_tokens"],
                              config.get("instruction_format", "mistral"))
    results = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i, row in enumerate(rows):
            cid = row["case_id"]
            decoded = {}
            for j, name in enumerate(BRANCHES):
                sample = dataset[i * len(BRANCHES) + j]
                with autocast_context(device):
                    decoded[name] = model.generate_report(collate_evidence([sample]), 256)
            result = {"case_id": cid, "domain": row["domain"], "original_report_split": row["original_report_split"],
                      "reference": row["reference"], "predictions": decoded,
                      "selection": read_json(cache / f"{cid}.json")}
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Generated {len(results)}/{len(rows)}: {cid}", flush=True)
    metrics = summarize(results)
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "generate"))
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cache = local_path(args.cache)
    rows = [json.loads(line) for line in local_path(MANIFEST).read_text(encoding="utf-8").splitlines()]
    if sorted(row["domain"] for row in rows) != ["isles"] * 5 + ["wmh"] * 5:
        raise ValueError("Expected five held-out cases per domain")
    if args.stage == "cache":
        cache.mkdir(parents=True, exist_ok=True)
        cache_cases(rows, cache, args.device)
    else:
        output = local_path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        generate(rows, cache, output, args.device)
