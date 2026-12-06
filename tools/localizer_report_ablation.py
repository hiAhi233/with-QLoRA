"""Matched five-domain ablation: uniform/raw, localized/raw, localized/ADM.

Preparation may read the explicitly supplied source dataset. All exported pixels,
runtime caches, manifests and outputs remain inside the project. No masks or
reference reports participate in slice selection or evidence encoding.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tarfile

import nibabel as nib
import numpy as np
import torch

from lesion_detector.io import sha256
from report_pipeline.data import ROOT, SEQUENCES, fingerprint, load_report_cases, local_path, read_json, write_json
from tools.domain_report_pilot import align_volume, axial, grayscale


TAG = "localizer_ablation_20261122"
BRANCHES = ("uniform_raw", "localized_raw", "localized_adm")
MANIFEST = "data/brain_mri_5domain/cases.jsonl"


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def uniform_indices(visible):
    if len(visible) < 3:
        raise ValueError("Fewer than three visible slices")
    return np.asarray(visible)[np.rint(np.asarray([.25, .5, .75]) * (len(visible) - 1)).astype(int)]


def selected_indices(positions, depth, sequences):
    if positions.shape != (3 * sequences * 9, 10):
        raise ValueError(f"Unexpected parent position shape: {positions.shape}")
    z = np.rint(positions.reshape(3, sequences, 9, 10)[:, 0, 0, 5] * (depth - 1)).astype(int)
    if len(set(z.tolist())) != 3 or np.any(z < 0) or np.any(z >= depth):
        raise ValueError("Invalid parent slice indices")
    return z


def positions_for(layers, sequences, depth):
    result = []
    for z in layers:
        for seq in sequences:
            known = {"FLAIR": "t2f", "T1": "t1n"}.get(seq, seq)
            code = [float(SEQUENCES.get(known) == k) for k in range(len(SEQUENCES))]
            diffusion = [float(seq == name) for name in ("DWI", "ADC")]
            result.extend(code + [z / max(depth - 1, 1), (y + .5) / 3, (x + .5) / 3] + diffusion
                          for y in range(3) for x in range(3))
    return np.asarray(result, dtype=np.float32)


def prepare(args):
    torch.set_num_threads(1)
    rows = load_report_cases(MANIFEST)
    tumors = {r["case_id"]: r for r in read_rows(local_path("data/brain_mri_3domain/cases.jsonl"))}
    sources = {}
    for name, seqs in (("ISLES22", ("DWI", "ADC")), ("WMH", ("FLAIR", "T1"))):
        for row in read_rows(args.source / name / "case_index.jsonl"):
            sources[row["case_id"]] = {seq: args.source / row["images"][seq] for seq in seqs}
    output = local_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    parent_path = local_path(args.parent_archive)
    # Keep only the tiny position arrays in memory, never the whole feature archive.
    with tarfile.open(parent_path, "r:") as archive:
        parent_positions = {}
        for row in rows:
            with archive.extractfile(f"mri_5domain/{row['case_id']}.npz") as stream:
                with np.load(io.BytesIO(stream.read()), allow_pickle=False) as f:
                    parent_positions[row["case_id"]] = f["positions"]

    def one(row):
        cid = row["case_id"]
        target = output / f"{cid}.npz"
        details = output / f"{cid}.json"
        if target.exists() and details.exists():
            return read_json(details)
        volumes = ({s: local_path(p) for s, p in tumors[cid]["volumes"].items()}
                   if cid in tumors else sources[cid])
        seqs = list(volumes)
        reference_seq = "t2f" if cid in tumors else seqs[0]
        reference = nib.as_closest_canonical(nib.load(volumes[reference_seq]))
        arrays, resampled = {}, []
        for seq, path in volumes.items():
            volume = nib.as_closest_canonical(nib.load(path))
            if cid in tumors:
                if volume.shape != reference.shape or not np.allclose(volume.affine, reference.affine, atol=1e-4, rtol=0):
                    raise ValueError(f"Unaligned tumor scan: {cid}")
            else:
                volume, changed = align_volume(volume, reference, 1)
                if changed:
                    resampled.append(seq)
            arrays[seq] = np.asanyarray(volume.dataobj)
        depth = reference.shape[2]
        visible = np.flatnonzero(np.any(arrays[reference_seq] > 0, axis=(0, 1)))
        uniform = uniform_indices(visible)
        selected = selected_indices(parent_positions[cid], depth, len(seqs))
        expected = positions_for(selected, seqs, depth)
        if not np.array_equal(expected, parent_positions[cid]):
            raise ValueError(f"Parent sequence/position encoding mismatch: {cid}")
        pixels = np.stack([[grayscale(axial(arrays[s], int(z))) for s in seqs]
                           for z in np.concatenate([uniform, selected])])
        identity = {"case_id": cid, "sequences": seqs, "depth": depth,
                    "uniform_z": uniform.tolist(), "localized_z": selected.tolist(),
                    "source_sha256": {s: sha256(p) for s, p in volumes.items()},
                    "secondary_resampled": resampled, "reference_report_used": False,
                    "ground_truth_mask_used": False}
        temporary = target.with_suffix(".partial.npz")
        np.savez_compressed(temporary, pixels=pixels, uniform_positions=positions_for(uniform, seqs, depth),
                            localized_positions=expected)
        temporary.replace(target)
        write_json(details, identity)
        return identity

    identities = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, value in enumerate(pool.map(one, rows), 1):
            identities.append(value)
            if i % 20 == 0 or i == len(rows):
                print(f"Prepared {i}/{len(rows)} paired pixel cases", flush=True)
    audit = {"protocol": TAG, "parent_archive_sha256": sha256(parent_path),
             "manifest_sha256": sha256(local_path(MANIFEST)),
             "counts": dict(Counter(r["split"] for r in rows)), "cases": identities}
    write_json(output / "audit.json", audit)
    archive_path = output.parent / "pixels.tar"
    temporary = archive_path.with_suffix(".partial.tar")
    with tarfile.open(temporary, "w") as archive:
        archive.add(output / "audit.json", arcname="pixels/audit.json")
        for row in rows:
            archive.add(output / f"{row['case_id']}.npz", arcname=f"pixels/{row['case_id']}.npz")
    temporary.replace(archive_path)
    print(f"Pixel archive ready: {archive_path}, {archive_path.stat().st_size / 1024**2:.1f} MiB", flush=True)


def cache(args):
    from report_pipeline.encoders import DinoEncoder, BiomedSemantics
    rows = load_report_cases(MANIFEST)
    output, parent, pixels = map(local_path, (args.output, args.parent_cache, args.pixels))
    audit = read_json(pixels / "audit.json")
    if audit["manifest_sha256"] != sha256(local_path(MANIFEST)):
        raise ValueError("Pixel manifest differs")
    evidence_config = read_json(local_path("configs/evidence_mri_triple.json"))
    concepts = read_json(local_path("configs/concepts_mri.json"))["concepts"]
    models = {str(p.relative_to(ROOT)): sha256(p) for folder in ("dinov2", "biomedclip", "biomedbert")
              for p in sorted(local_path(f"weights/{folder}").iterdir())
              if p.suffix in (".json", ".bin", ".safetensors", ".txt")}
    for branch in BRANCHES:
        directory = output / branch
        directory.mkdir(parents=True, exist_ok=True)
        identity = {"format": "localizer-report-ablation-v1", "branch": branch,
                    "pixel_audit_sha256": sha256(pixels / "audit.json"),
                    "parent_cache_sha256": sha256(parent / "identity.json"), "models": models,
                    "selection": "visible_quartiles_25_50_75" if branch == BRANCHES[0] else "parent_top3",
                    "train_from": "same_base_seed0_no_report_adapter", "concepts": concepts}
        if branch == "localized_adm":
            identity = read_json(parent / "identity.json")
        if (directory / "identity.json").exists() and read_json(directory / "identity.json") != identity:
            raise ValueError(f"Stale ablation cache: {branch}")
        write_json(directory / "identity.json", identity)
    dino = DinoEncoder(evidence_config["dinov2_dir"], args.device, 3)
    classifier = BiomedSemantics(evidence_config["biomedclip_dir"], evidence_config["biomedbert_dir"], concepts, args.device)
    for i, row in enumerate(rows, 1):
        cid = row["case_id"]
        paths = {b: output / b / f"{cid}.npz" for b in BRANCHES}
        if all(p.exists() for p in paths.values()):
            continue
        with np.load(parent / f"{cid}.npz", allow_pickle=False) as f:
            full = {k: f[k] for k in ("visual", "semantic", "scores", "positions")}
        with np.load(pixels / f"{cid}.npz", allow_pickle=False) as f:
            images, positions = f["pixels"], f["uniform_positions"]
            if not np.array_equal(f["localized_positions"], full["positions"]):
                raise ValueError(f"Unmatched localized case: {cid}")
        raw = images.reshape(-1, 224, 224)
        with torch.inference_mode():
            visual = torch.cat([dino(raw[j:j + 4]).flatten(0, 1)
                                for j in range(0, len(raw), 4)]).cpu().numpy()
            sem, scores = classifier(raw[:len(raw) // 2])
        n = len(visual) // 2
        streams = {"uniform_raw": {"visual": visual[:n], "positions": positions,
                                   "semantic": sem.cpu().numpy(), "scores": scores.cpu().numpy()},
                   "localized_raw": {**full, "visual": visual[n:]}, "localized_adm": full}
        if not all(np.isfinite(v).all() for values in streams.values() for v in values.values()):
            raise ValueError(f"Nonfinite evidence: {cid}")
        assert np.array_equal(streams["localized_raw"]["scores"], full["scores"])
        for branch, arrays in streams.items():
            if paths[branch].exists():
                continue
            temporary = paths[branch].with_suffix(".partial.npz")
            np.savez_compressed(temporary, **arrays, identity=np.asarray(fingerprint({"case": cid, "branch": branch,
                               "cache": sha256(output / branch / "identity.json")})))
            temporary.replace(paths[branch])
        if i % 20 == 0 or i == len(rows):
            print(f"Encoded {i}/{len(rows)} matched three-arm cases", flush=True)
    write_json(output / "status.json", {"status": "complete", "cases": len(rows), "branches": BRANCHES})


def summarize(args):
    from tools.evaluate_five_domain_report import lexical, SECTIONS, report_concepts
    from tools.compare_report_sections import read_predictions, normalized, sides, sites
    from rouge_score.rouge_scorer import RougeScorer
    rows = [r for r in load_report_cases(MANIFEST) if r["split"] == "test"]
    output = local_path(args.output)
    result = {"scale": "0..1", "protocol": TAG, "cases": len(rows), "branches": {},
              "clinical_audit_scope": "Lexical mention checks only, not adjudicated clinical accuracy; no negation handling."}
    lookups = {}
    for branch in BRANCHES:
        predictions = read_predictions(output / branch / "test_predictions.jsonl", {r["case_id"]: r for r in rows})
        lookups[branch] = predictions
        groups = {"all": rows, **{d: [r for r in rows if r["domain"] == d] for d in sorted({r["domain"] for r in rows})}}
        summaries = {}
        for name, group in groups.items():
            stats = lexical(group, predictions)
            normalized_counts = Counter(normalized(predictions[r["case_id"]]) for r in group)
            stats["unique_normalized_reports"] = len(normalized_counts)
            stats["largest_identical_report_group"] = max(normalized_counts.values())
            labels = sorted({r["domain"] for r in rows})
            reference_mentions = [set(report_concepts(r["report"])) for r in group]
            generated_mentions = [set(report_concepts(predictions[r["case_id"]])) for r in group]
            mention_f1 = {}
            for label in labels:
                tp = sum(label in ref and label in pred for ref, pred in zip(reference_mentions, generated_mentions))
                denominator = sum(label in v for v in reference_mentions) + sum(label in v for v in generated_mentions)
                mention_f1[label] = 2 * tp / denominator if denominator else None
            stats["impression_disease_mention_f1"] = mention_f1
            for section in ("Findings", "Impression"):
                idx = 1 if section == "Findings" else 2
                reference = {r["case_id"]: SECTIONS.fullmatch(r["report"]) for r in group}
                generated = {r["case_id"]: SECTIONS.fullmatch(predictions[r["case_id"]]) for r in group}
                for feature, extractor in (("side", sides), ("site", sites)):
                    eligible = [r["case_id"] for r in group if reference[r["case_id"]] and extractor(reference[r["case_id"]][idx])]
                    matched = sum(bool(generated[c]) and extractor(generated[c][idx]) == extractor(reference[c][idx]) for c in eligible)
                    stats[f"{section}_{feature}_mention_exact"] = {"matched": matched, "eligible": len(eligible)}
            summaries[name] = stats
        result["branches"][branch] = summaries
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    rng = np.random.default_rng(20261122)
    boot = rng.integers(0, len(rows), size=(2000, len(rows)))
    result["paired_ROUGE_L_differences"] = {}
    for first, second in (("localized_raw", "uniform_raw"), ("localized_adm", "localized_raw"),
                          ("localized_adm", "uniform_raw")):
        delta = np.asarray([scorer.score(r["report"], lookups[first][r["case_id"]])["rougeL"].fmeasure
                            - scorer.score(r["report"], lookups[second][r["case_id"]])["rougeL"].fmeasure for r in rows])
        result["paired_ROUGE_L_differences"][f"{first}_minus_{second}"] = {
            "mean": float(delta.mean()), "case_bootstrap_95pct": np.quantile(delta[boot].mean(1), [.025, .975]).tolist(),
            "scope": "Single training seed; case bootstrap measures case sampling variation, not training-seed variation or patient-cluster uncertainty."}
    write_json(output / "comparison.json", result)
    examples = [{"case_id": r["case_id"], "domain": r["domain"], "reference": r["report"],
                 **{b: lookups[b][r["case_id"]] for b in BRANCHES}} for r in rows]
    (output / "report_comparisons.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in examples), encoding="utf-8")
    print(json.dumps({b: result["branches"][b]["all"] for b in BRANCHES}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--parent-archive", default="caches/five_domain_upload/five_domain_evidence.tar")
    p.add_argument("--output", default=f"experiments/{TAG}/pixels")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("cache")
    p.add_argument("--pixels", default=f"experiments/{TAG}/pixels")
    p.add_argument("--parent-cache", default="caches/mri_5domain")
    p.add_argument("--output", default=f"caches/{TAG}")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("summarize")
    p.add_argument("--output", default=f"results/{TAG}")
    args = parser.parse_args()
    {"prepare": prepare, "cache": cache, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
