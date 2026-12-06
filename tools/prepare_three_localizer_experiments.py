"""Prepare the three fixed K=32 localization experiments requested on 2026-11-20.

Experiments:
  1. ISLES22 alone: 16 lesion-positive + 16 lesion-free DWI slices.
  2. WMH alone: 16 WMH-positive + 16 WMH-free FLAIR slices.
  3. Five-domain joint: GLI/MEN/MET/ISLES/WMH positive quotas 3/3/3/3/4
     and the same quotas for lesion-free slices (16 + 16 support images).

All exported NPZ files live below the requested project directory.  Source NIfTI
paths are retained only in the audit file for provenance; training manifests have
no dependency on the source dataset folders.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import torch
from torch.nn import functional as F

from lesion_detector.data import GRID, SliceDataset
from lesion_detector.io import write_json
from tools.prepare_slices import input_image, plane


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_RADGENOME = Path(r"E:\暂存\RadGenome-Brain_MRI")
DEFAULT_MEN = Path(r"E:\暂存\BraTS_MEN")
DEFAULT_MET = Path(r"E:\暂存\BraTS_MET")
DEFAULT_GLI = Path(r"D:\图神经网络\小样本原型学习\数据集\RadGenome-Brain_MRI\BraTS_GLI")
DEFAULT_OUTPUT = PROJECT / "experiments" / "localizer_three_runs_20261120"

DOMAINS = ("gli", "men", "met", "isles", "wmh")
JOINT_QUOTAS = {"gli": 3, "men": 3, "met": 3, "isles": 3, "wmh": 4}
MAX_SUPPORT = {"gli": 3, "men": 3, "met": 3, "isles": 16, "wmh": 16}
DOMAIN_SEEDS = {"gli": 101, "men": 211, "met": 307, "isles": 401, "wmh": 503}


@dataclass(frozen=True)
class CaseInfo:
    domain: str
    case_id: str
    patient_id: str
    image: Path
    mask: Path
    positive: tuple[int, ...]
    negative: tuple[int, ...]
    lesion_area: tuple[int, ...]


@dataclass(frozen=True)
class SliceSpec:
    domain: str
    case_id: str
    patient_id: str
    split: str
    label: int
    z: int
    image: Path
    mask: Path

    @property
    def id(self) -> str:
        return f"{self.domain}_{self.case_id}_z{self.z:04d}"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def canonical(path: Path):
    image = nib.as_closest_canonical(nib.load(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3-D NIfTI: {path}")
    return image


def same_geometry(a, b) -> bool:
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)


def aligned_mask(image, mask, domain: str, case: str):
    """Return discrete labels on the image grid using nearest-neighbour sampling."""
    if same_geometry(image, mask):
        return mask
    # WMH challenge masks are supplied on the preprocessed FLAIR grid, but some
    # NIfTI headers differ by sub-voxel rounding.  Preserve discrete labels while
    # reconciling those headers.  Other domains must be exactly aligned.
    if domain != "wmh" or image.shape != mask.shape:
        raise ValueError(f"{domain}/{case}: image and mask geometry differ")
    return resample_from_to(mask, image, order=0, mode="constant", cval=0)


def patient_id(domain: str, case: str) -> str:
    return case.rsplit("-", 1)[0] if domain in {"gli", "men", "met"} else case


def source_cases(radgenome: Path, gli: Path, men: Path, met: Path):
    result = {domain: {} for domain in DOMAINS}
    tumor_roots = {"gli": gli / "images", "men": men / "images", "met": met / "images"}
    prefixes = {"gli": "BraTS-GLI", "men": "BraTS-MEN", "met": "BraTS-MET"}
    for domain, root in tumor_roots.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        for folder in root.iterdir():
            if not folder.is_dir() or not folder.name.startswith(prefixes[domain]):
                continue
            case = folder.name
            image = folder / f"{case}-t2f.nii.gz"
            mask = folder / f"{case}-seg.nii.gz"
            if image.is_file() and mask.is_file():
                result[domain][case] = (image, mask)

    for row in jsonl(radgenome / "ISLES22" / "case_index.jsonl"):
        result["isles"][row["case_id"]] = (radgenome / row["images"]["DWI"], radgenome / row["mask"])
    for row in jsonl(radgenome / "WMH" / "case_index.jsonl"):
        result["wmh"][row["case_id"]] = (radgenome / row["images"]["FLAIR"], radgenome / row["mask"])
    return result


def split_cases(radgenome: Path):
    raw = read_json(radgenome / "train_val_test_split.json")
    result = {domain: {split: [] for split in ("train", "val", "test")} for domain in DOMAINS}
    for split, names in raw.items():
        for name in names:
            domain = case = None
            if name.startswith("BraTS-GLI-") and name.endswith("-t2f"):
                domain, case = "gli", name[:-4]
            elif name.startswith("BraTS-MEN-") and name.endswith("-t2f"):
                domain, case = "men", name[:-4]
            elif name.startswith("BraTS-MET-") and name.endswith("-t2f"):
                domain, case = "met", name[:-4]
            elif name.startswith("sub-strokecase") and name.endswith("_dwi"):
                domain, case = "isles", name[:-4]
            elif name.endswith("_FLAIR") and name.startswith(("GE3T_", "Singapore_", "Utrecht_")):
                domain, case = "wmh", name[:-6]
            if domain is not None:
                result[domain][split].append(case)
    return result


def patient_disjoint_candidates(domain: str, assigned, available):
    by_split = {split: [case for case in assigned[domain][split] if case in available]
                for split in ("train", "val", "test")}
    test_patients = {patient_id(domain, case) for case in by_split["test"]}
    val_patients = {patient_id(domain, case) for case in by_split["val"]} - test_patients
    train_patients = ({patient_id(domain, case) for case in by_split["train"]}
                      - test_patients - val_patients)
    permitted = {"train": train_patients, "val": val_patients, "test": test_patients}
    clean = {}
    for split, cases in by_split.items():
        seen = set()
        clean[split] = []
        for case in sorted(cases):
            pid = patient_id(domain, case)
            if pid in permitted[split] and pid not in seen:
                clean[split].append(case)
                seen.add(pid)
    return clean


def target_and_ignore(domain: str, raw: np.ndarray):
    if domain == "wmh":
        return raw == 1, raw == 2
    return raw > 0, np.zeros(raw.shape, dtype=bool)


def inspect_case(domain: str, case: str, paths) -> CaseInfo | None:
    image_path, mask_path = paths
    image = canonical(image_path)
    mask = aligned_mask(image, canonical(mask_path), domain, case)
    raw = np.asanyarray(image.dataobj)
    labels = np.asanyarray(mask.dataobj)
    if not np.isfinite(raw).all() or not np.isfinite(labels).all():
        raise ValueError(f"{domain}/{case}: non-finite volume")
    target, ignore = target_and_ignore(domain, labels)
    brain = np.count_nonzero(raw > 0, axis=(0, 1))
    lesion = np.count_nonzero(target, axis=(0, 1))
    ignored = np.count_nonzero(ignore, axis=(0, 1))
    positive = np.flatnonzero((lesion > 0) & (brain > 0))
    if not len(positive):
        return None
    z = np.arange(len(brain))
    far = np.min(np.abs(z[:, None] - positive[None, :]), axis=1) >= 3
    negative = np.flatnonzero((lesion == 0) & (ignored == 0) & far & (brain >= .35 * brain.max()))
    if not len(negative):
        return None
    return CaseInfo(domain, case, patient_id(domain, case), image_path, mask_path,
                    tuple(map(int, positive)), tuple(map(int, negative)), tuple(map(int, lesion)))


def eligible_cases(domain: str, split: str, candidates, sources, wanted: int, min_positive: int, min_negative: int):
    rng = np.random.default_rng(DOMAIN_SEEDS[domain] + {"train": 0, "val": 10, "test": 20}[split])
    found = []
    for case in rng.permutation(candidates[split]):
        info = inspect_case(domain, str(case), sources[domain][str(case)])
        if info is not None and len(info.positive) >= min_positive and len(info.negative) >= min_negative:
            found.append(info)
        if len(found) == wanted:
            break
    if len(found) != wanted:
        raise ValueError(f"{domain}/{split}: found {len(found)} eligible cases, need {wanted}")
    return found


def positive_slices(case: CaseInfo, count: int):
    ranked = sorted(case.positive, key=lambda z: (case.lesion_area[z], z))
    if count == 1:
        return [ranked[-1]]
    indexes = np.linspace(0, len(ranked) - 1, count).round().astype(int)
    return [ranked[i] for i in indexes]


def negative_slices(case: CaseInfo, anchors, count: int):
    available = list(case.negative)
    chosen = []
    for anchor in list(anchors)[:count]:
        index = min(range(len(available)), key=lambda i: (abs(available[i] - anchor), available[i]))
        chosen.append(available.pop(index))
    while len(chosen) < count:
        target = (len(chosen) + .5) * len(available) / max(count - len(chosen), 1)
        index = min(range(len(available)), key=lambda i: abs(i - target))
        chosen.append(available.pop(index))
    return chosen


def spec(case: CaseInfo, split: str, label: int, z: int):
    return SliceSpec(case.domain, case.case_id, case.patient_id, split, label, int(z), case.image, case.mask)


def select_domain(domain: str, candidates, sources):
    support_count = MAX_SUPPORT[domain]
    train_cases = eligible_cases(domain, "train", candidates, sources, support_count * 2, 1, 1)
    positive_cases = train_cases[:support_count]
    negative_cases = train_cases[support_count:]
    positive = [spec(case, "train", 1, positive_slices(case, 1)[0]) for case in positive_cases]
    negative = []
    for case, reference in zip(negative_cases, positive):
        z = negative_slices(case, [reference.z], 1)[0]
        negative.append(spec(case, "train", 0, z))

    heldout = {}
    for split, cases_wanted, per_label in (("val", 6, 2), ("test", 12, 3)):
        cases = eligible_cases(domain, split, candidates, sources, cases_wanted, per_label, per_label)
        rows = []
        for case in cases:
            positives = positive_slices(case, per_label)
            negatives = negative_slices(case, positives, per_label)
            rows.extend(spec(case, split, 1, z) for z in positives)
            rows.extend(spec(case, split, 0, z) for z in negatives)
        heldout[split] = rows
    return {"positive": positive, "negative": negative, **heldout}


def export_cache(cache: Path, selections):
    cache.mkdir(parents=True, exist_ok=False)
    all_specs = {}
    for selection in selections.values():
        for key in ("positive", "negative", "val", "test"):
            for item in selection[key]:
                prior = all_specs.setdefault(item.id, item)
                if prior != item:
                    raise ValueError(f"Conflicting slice id: {item.id}")
    grouped = defaultdict(list)
    for item in all_specs.values():
        grouped[(item.domain, item.case_id)].append(item)
    index = {}
    for number, ((domain, case), items) in enumerate(sorted(grouped.items()), 1):
        image = canonical(items[0].image)
        mask = aligned_mask(image, canonical(items[0].mask), domain, case)
        labels = np.asanyarray(mask.dataobj)
        for item in sorted(items, key=lambda x: x.z):
            raw = plane(image, item.z).astype(np.float32, copy=False)
            label_plane = plane(mask, item.z)
            target, ignore = target_and_ignore(domain, label_plane)
            image224, roi = input_image(raw, "mri_flair", None)
            native = torch.from_numpy(target.astype(np.float32))[None, None]
            hard = F.adaptive_max_pool2d(native, GRID)[0, 0].numpy() > 0
            soft = F.adaptive_avg_pool2d(native, GRID)[0, 0].numpy()
            ignore224 = F.adaptive_max_pool2d(
                torch.from_numpy(ignore.astype(np.float32))[None, None], GRID
            )[0, 0].numpy() > 0
            roi = (roi & ~ignore224) | hard
            if int(hard.any()) != item.label:
                raise ValueError(f"{item.id}: exported label differs from selection")
            path = cache / f"{item.id}.npz"
            np.savez_compressed(path, image=image224, mask224=hard, roi224=roi,
                                soft224=soft, ignore224=ignore224)
            index[item.id] = path
        if number % 20 == 0 or number == len(grouped):
            print(f"Prepared source cases: {number}/{len(grouped)}", flush=True)
    return index


def assemble(directory: Path, rows, cache_index, profile: str):
    directory.mkdir(parents=True, exist_ok=False)
    slices = directory / "slices"
    slices.mkdir()
    manifest_rows = []
    ids = set()
    for number, item in enumerate(rows):
        if item.id in ids:
            raise ValueError(f"Duplicate slice in one experiment: {item.id}")
        ids.add(item.id)
        destination = slices / f"{number:04d}_{item.domain}.npz"
        shutil.copy2(cache_index[item.id], destination)
        manifest_rows.append({
            "id": item.id,
            "case_id": f"{item.domain}:{item.patient_id}",
            "split": item.split,
            "label": item.label,
            "sample": destination.relative_to(directory).as_posix(),
            "domain": item.domain,
            "z": item.z,
        })
    manifest = directory / "dataset.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest_rows),
                        encoding="utf-8")
    counts = dict(Counter(row["split"] for row in manifest_rows))
    write_json(directory / "dataset_info.json", {
        "input_profile": profile,
        "mode": "brain_mri_axial_p01_p99",
        "counts": counts,
        "domain_counts": {
            split: dict(Counter(row["domain"] for row in manifest_rows if row["split"] == split))
            for split in ("train", "val", "test")
        },
    })
    dataset = SliceDataset(manifest)
    dataset.require_support(16, 16)
    for split_rows in dataset.rows.values():
        for row in split_rows:
            dataset.read(row)
    return manifest_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radgenome", type=Path, default=DEFAULT_RADGENOME)
    parser.add_argument("--gli", type=Path, default=DEFAULT_GLI)
    parser.add_argument("--men", type=Path, default=DEFAULT_MEN)
    parser.add_argument("--met", type=Path, default=DEFAULT_MET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for path in (args.radgenome, args.gli, args.men, args.met):
        path.resolve(strict=True)
    if args.output.exists():
        if any(args.output.iterdir()):
            raise FileExistsError(f"Output is not empty: {args.output}")
    else:
        args.output.mkdir(parents=True)

    sources = source_cases(args.radgenome, args.gli, args.men, args.met)
    assigned = split_cases(args.radgenome)
    candidates = {domain: patient_disjoint_candidates(domain, assigned, sources[domain]) for domain in DOMAINS}
    selections = {}
    for domain in DOMAINS:
        selections[domain] = select_domain(domain, candidates[domain], sources)
        print(f"Selected fixed support/val/test for {domain}", flush=True)

    cache_index = export_cache(args.output / "prepared_cache", selections)
    isles_rows = (selections["isles"]["positive"] + selections["isles"]["negative"]
                  + selections["isles"]["val"] + selections["isles"]["test"])
    wmh_rows = (selections["wmh"]["positive"] + selections["wmh"]["negative"]
                + selections["wmh"]["val"] + selections["wmh"]["test"])
    joint_train = []
    for domain in DOMAINS:
        quota = JOINT_QUOTAS[domain]
        joint_train += selections[domain]["positive"][:quota]
        joint_train += selections[domain]["negative"][:quota]
    joint_rows = joint_train
    for split in ("val", "test"):
        for domain in DOMAINS:
            joint_rows += selections[domain][split]

    outputs = {
        "isles": (isles_rows, "isles22_dwi_axial_p01_p99_target_nonzero_v1"),
        "wmh": (wmh_rows, "wmh_flair_axial_p01_p99_target_label1_ignore_label2_v1"),
        "joint5": (joint_rows, "brain_mri_mixed_t2flair_dwi_axial_p01_p99_five_domain_v1"),
    }
    assembled = {}
    for name, (rows, profile) in outputs.items():
        assembled[name] = assemble(args.output / f"data_{name}", rows, cache_index, profile)
        print(f"Assembled data_{name}: {dict(Counter(row['split'] for row in assembled[name]))}", flush=True)

    config = read_json(PROJECT / "configs" / "k32.json")
    for name in outputs:
        write_json(args.output / f"config_{name}.json", config)

    wmh_values = Counter()
    for _, mask_path in sources["wmh"].values():
        values, counts = np.unique(np.asanyarray(nib.load(mask_path).dataobj), return_counts=True)
        wmh_values.update({str(float(value)): int(count) for value, count in zip(values, counts)})
    audit = {
        "protocol": "Three independent K=32 experiments; each training run starts from the same frozen BiomedCLIP backbone.",
        "seed_policy": DOMAIN_SEEDS,
        "joint_support_quotas_per_label": JOINT_QUOTAS,
        "support_definition": "Every support slice is from a distinct patient; negative slices are at least three axial indices away from any labelled lesion slice.",
        "validation_definition": "Six held-out patients per domain, two positive and two negative slices per patient (24/domain).",
        "test_definition": "Twelve held-out patients per domain, three positive and three negative slices per patient (72/domain).",
        "modalities": {"gli": "T2-FLAIR", "men": "T2-FLAIR", "met": "T2-FLAIR", "isles": "DWI", "wmh": "FLAIR"},
        "mask_rules": {
            "gli_men_met": "all nonzero segmentation labels are whole lesion",
            "isles": "all nonzero ISLES stroke mask voxels are lesion; DWI is used because it is natively aligned to the mask",
            "wmh": "label 1 is WMH; label 2 is other pathology and is excluded from the evaluation ROI",
        },
        "wmh_alignment": "Nearest-neighbour label resampling is applied only when FLAIR/mask shapes match but official NIfTI affines differ by header rounding.",
        "wmh_native_label_voxels": dict(wmh_values),
        "source_roots": {"radgenome": str(args.radgenome), "gli": str(args.gli), "men": str(args.men), "met": str(args.met)},
        "runtime_self_contained": "All NPZ inputs used by the three manifests are copied below this experiment directory.",
        "selected_cases": {
            domain: {
                "train_positive": [x.case_id for x in selections[domain]["positive"]],
                "train_negative": [x.case_id for x in selections[domain]["negative"]],
                "val": sorted({x.case_id for x in selections[domain]["val"]}),
                "test": sorted({x.case_id for x in selections[domain]["test"]}),
            } for domain in DOMAINS
        },
        "experiment_counts": {
            name: {
                "split": dict(Counter(row["split"] for row in rows)),
                "train_domain_label": {
                    f"{domain}_{label}": sum(row["split"] == "train" and row["domain"] == domain and row["label"] == label for row in rows)
                    for domain in DOMAINS for label in (0, 1)
                },
            } for name, rows in assembled.items()
        },
    }
    write_json(args.output / "split_audit.json", audit)
    print(f"Prepared all three experiments: {args.output}", flush=True)


if __name__ == "__main__":
    main()
