"""Search the validation set for checkpoints and operating thresholds."""
import numpy as np

from .metrics import image_auc, pixel_ranking, region_metrics, threshold_candidates

EPS = 1e-12


def choose_reference(scores, masks, rois, max_fp):
    entries = [region_metrics(scores, masks, t, rois) for t in threshold_candidates(scores, masks, rois)]
    return max((x for x in entries if x["normal_fp_area"] <= max_fp + EPS), key=lambda x: x["dice_micro"])


def lesion_key(metrics, reference, max_fp):
    d, r, f = (metrics[k] for k in ("dice_micro", "small_lesion_recall", "normal_fp_area"))
    d0, r0, f0 = (reference[k] for k in ("dice_micro", "small_lesion_recall", "normal_fp_area"))
    if f > max_fp + EPS:
        return (0, -1e6 - f)
    passed = d + EPS >= d0 and r + EPS >= r0 and f <= f0 + EPS
    quality = .5 * d + .3 * r + .2 * metrics["lesion_recall"] - 2 * f
    penalty = max(0, d0 - d) + max(0, r0 - r) + 10 * max(0, f - f0)
    return (int(passed), quality if passed else quality - penalty)


def choose_lesion(global_maps, local_maps, masks, rois, reference, config):
    best = None
    for alpha in config["zoom_weights"]:
        scores = (1 - alpha) * global_maps + alpha * local_maps
        for threshold in threshold_candidates(scores, masks, rois):
            roi = region_metrics(scores, masks, threshold, rois)
            key = lesion_key(roi, reference, config["max_normal_fp"])
            if best is None or key > best["key"]:
                best = {"key": key, "alpha": alpha, "threshold": threshold, "roi": roi, "guard_passed": bool(key[0])}
    return best


def choose_foreground(scores, masks, rois, anchor, config):
    full_grid = [np.ones_like(mask) for mask in masks]
    ranking = {"image_auroc": image_auc(scores, masks), **pixel_ranking(scores, masks)}
    thresholds = set(threshold_candidates(scores, masks, rois) + threshold_candidates(scores, masks, full_grid))
    thresholds.add(anchor["threshold"])
    best = None
    for threshold in sorted(thresholds):
        roi = region_metrics(scores, masks, threshold, rois)
        full = region_metrics(scores, masks, threshold)
        dice_drop = max(0, anchor["roi"]["dice_micro"] - roi["dice_micro"])
        recall_drop = max(0, anchor["roi"]["small_lesion_recall"] - roi["small_lesion_recall"])
        fp_rise = max(0, roi["normal_fp_area"] - anchor["roi"]["normal_fp_area"])
        guard = {
            "roi_dice": dice_drop <= config["dice_tolerance"] + EPS,
            "small_lesion_recall": recall_drop <= config["recall_tolerance"] + EPS,
            "roi_false_positives": fp_rise <= config["normal_fp_tolerance"] + EPS,
            "full_false_positives": full["normal_fp_area"] <= config["max_normal_fp"] + EPS,
            "image_auroc": ranking["image_auroc"] + EPS >= anchor["ranking"]["image_auroc"],
            "pixel_auroc": ranking["pixel_auroc"] >= anchor["ranking"]["pixel_auroc"] + config["min_pixel_auc_gain"],
        }
        passed = all(guard.values())
        quality = .5 * (ranking["pixel_auroc"] + ranking["image_auroc"]) + .1 * full["dice_micro"]
        quality -= 2 * dice_drop + 2 * recall_drop + 5 * fp_rise
        quality -= max(0, full["normal_fp_area"] - config["max_normal_fp"])
        key = (int(passed), quality, full["dice_micro"], roi["dice_micro"])
        if best is None or key > best["key"]:
            best = {"key": key, "threshold": threshold, "full": full, "roi": roi,
                    "ranking": ranking, "guard_passed": passed, "guard": guard}
    return best
