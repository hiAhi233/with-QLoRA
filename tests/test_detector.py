"""Checks for data leakage, score fusion, metrics, and the foreground gate."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lesion_detector.data import SliceDataset, SliceSample
from lesion_detector.losses import foreground_regions
from lesion_detector.metrics import pixel_ranking, region_metrics
from lesion_detector.model import DetectorHeads, LesionHead
from lesion_detector.views import fuse_views


class DetectorTests(unittest.TestCase):
    def test_manifest_rejects_cross_split_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for i, split in enumerate(("train", "val", "test")):
                path = root / f"{i}.npz"
                path.touch()
                rows.append({"id": str(i), "case_id": "same", "label": 0, "split": split, "sample": path.name})
            path = root / "dataset.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "patient appears in multiple splits"):
                SliceDataset(path)

    def test_small_and_large_lesions_get_equal_coverage_weight(self):
        gt = np.zeros((8, 8), dtype=bool)
        gt[1, 1] = True
        gt[4:6, 4:6] = True
        sample = SliceSample(np.zeros_like(gt, dtype=np.uint8), gt, np.ones_like(gt), gt.astype(np.float32))
        weights = sample.targets()["lesion_weights"]
        self.assertEqual(float(weights[1, 1]), 1)
        self.assertEqual(float(weights[4:6, 4:6].sum()), 1)

    def test_lesion_overrides_roi_and_buffer_is_ignored(self):
        roi = torch.zeros((1, 16, 16), dtype=torch.bool)
        roi[:, 3:10, 3:10] = True
        lesion = torch.zeros_like(roi)
        lesion[:, 13, 13] = True
        fg, bg = foreground_regions(roi, lesion)
        self.assertTrue(fg[0, 13, 13])
        self.assertFalse(fg[0, 3, 3] | bg[0, 3, 3])
        self.assertTrue(bg[0, 0, 0])
        self.assertFalse((fg & bg).any())

    def test_head_counts_and_foreground_product(self):
        head = LesionHead()
        model = DetectorHeads(head.state_dict()).train()
        self.assertEqual(sum(p.numel() for p in model.lesion.parameters()), 1229761)
        self.assertEqual(sum(p.numel() for p in model.foreground.parameters()), 76993)
        self.assertTrue(all(not p.requires_grad for p in model.lesion.parameters()))
        features = torch.zeros(1, 3, 512, 14, 14)
        lesion, fg, score = model(features)
        torch.testing.assert_close(score, lesion * fg)

    def test_fuse_product_before_view_mixing(self):
        lesion = torch.zeros(5, 224, 224)
        fg = torch.ones_like(lesion)
        lesion[0] = 1
        fg[0] = 0
        self.assertTrue((fuse_views(lesion * fg, .5) == 0).all())
        self.assertTrue((fuse_views(lesion, .5) * fuse_views(fg, .5) > 0).all())

    def test_tie_aware_ranking_and_full_grid_dice(self):
        scores = [np.array([[.3, .3], [.2, .1]])]
        masks = [np.array([[True, False], [False, False]])]
        ranking = pixel_ranking(scores, masks)
        self.assertAlmostEqual(ranking["pixel_auroc"], 5 / 6)
        self.assertAlmostEqual(ranking["pixel_ap"], .5)
        self.assertAlmostEqual(region_metrics(scores, masks, .3)["dice_micro"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
