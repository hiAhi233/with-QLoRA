"""Fixed JSONL splits and standardized 2-D slices."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_components
import torch

GRID = (224, 224)
SPLITS = ("train", "val", "test")
CONNECTIVITY = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class SliceRecord:
    id: str
    case_id: str
    split: str
    label: int
    sample: Path


@dataclass
class SliceSample:
    image: np.ndarray
    hard: np.ndarray
    roi: np.ndarray
    soft: np.ndarray

    def targets(self):
        components, _ = connected_components(self.hard, CONNECTIVITY)
        size = np.bincount(components[self.roi], minlength=int(components.max()) + 1)
        weights = np.zeros_like(size, dtype=np.float32)
        np.divide(1, size, out=weights, where=size > 0)
        weights[0] = 0
        return {
            "hard": torch.from_numpy(self.hard),
            "roi": torch.from_numpy(self.roi),
            "soft": torch.from_numpy(self.soft),
            "lesion_weights": torch.from_numpy(weights[components] * self.roi),
        }


class SliceDataset:
    def __init__(self, manifest):
        self.manifest = Path(manifest).resolve(strict=True)
        self.rows = {split: [] for split in SPLITS}
        ids = set()
        paths = set()
        patients = {}
        for line_num, line in enumerate(self.manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sid, case, split, label = (row[key] for key in ("id", "case_id", "split", "label"))
                if not all(isinstance(x, str) and x.strip() == x and x for x in (sid, case)):
                    raise ValueError("id and case_id must be nonempty strings")
                if split not in SPLITS or type(label) is not int or label not in (0, 1):
                    raise ValueError("invalid split or label")
                relative = Path(row["sample"])
                path = (self.manifest.parent / relative).resolve(strict=True)
                if relative.is_absolute() or not path.is_relative_to(self.manifest.parent) or path.suffix.lower() != ".npz":
                    raise ValueError("sample must name an NPZ under the manifest directory")
                if not path.is_file() or sid in ids or path in paths:
                    raise ValueError("missing or duplicated sample")
                if patients.setdefault(case, split) != split:
                    raise ValueError(f"patient appears in multiple splits: {case}")
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f"{self.manifest.name}:{line_num}: {exc}") from exc
            self.rows[split].append(SliceRecord(sid, case, split, label, path))
            ids.add(sid)
            paths.add(path)
        if any(not rows for rows in self.rows.values()):
            raise ValueError("Manifest must contain train, val and test rows")

    def require_support(self, normal_count, abnormal_count):
        train = self.rows["train"]
        if Counter(row.label for row in train) != {0: normal_count, 1: abnormal_count}:
            raise ValueError(f"Expected {normal_count} negative + {abnormal_count} positive training slices")
        if len({row.case_id for row in train}) != len(train):
            raise ValueError("Each support slice must come from a distinct patient group")

    @staticmethod
    def read(row):
        with np.load(row.sample, allow_pickle=False) as data:
            image = data["image"]
            hard = data["mask224"]
            roi = data["roi224"]
            soft = data["soft224"] if "soft224" in data else hard.astype(np.float32)
        if any(array.shape != GRID for array in (image, hard, roi, soft)) or image.dtype != np.uint8:
            raise ValueError(f"{row.id}: expected 224x224 arrays and uint8 image")
        if not all(np.isin(array, [0, 1]).all() for array in (hard, roi)):
            raise ValueError(f"{row.id}: masks must be binary")
        if not np.isfinite(soft).all() or (soft < 0).any() or (soft > 1).any() or (soft[~hard.astype(bool)] > 0).any():
            raise ValueError(f"{row.id}: invalid soft mask")
        if not roi.any() or int(hard.any()) != row.label:
            raise ValueError(f"{row.id}: empty ROI or label disagrees with mask")
        return SliceSample(image, hard.astype(bool), roi.astype(bool), soft.astype(np.float32))
