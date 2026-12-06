"""Full-grid ranking, overlap and strict connected-component recall."""
import math

import numpy as np
from scipy.ndimage import label as connected_components
from scipy.stats import rankdata

from .data import CONNECTIVITY


def image_auc(scores, masks):
    positive = np.array([bool(mask.any()) for mask in masks], dtype=bool)
    count = int(positive.sum())
    negative = len(positive) - count
    if not count or not negative:
        return None
    ranks = rankdata([float(score.max()) for score in scores], method="average")
    return float((ranks[positive].sum() - count * (count + 1) / 2) / (count * negative))


def pixel_ranking(scores, masks, rois=None):
    """Exact pooled AUROC/AP. ROI-masked scores place all outside scores last."""
    def pairs():
        for i, (score, mask) in enumerate(zip(scores, masks)):
            yield (score if rois is None else np.where(rois[i], score, -1.)), mask

    positives = np.concatenate([score[mask] for score, mask in pairs()])
    total_pos = positives.size
    total_neg = sum(mask.size for mask in masks) - total_pos
    if not total_pos or not total_neg:
        return {"pixel_auroc": None, "pixel_ap": None}
    levels, counts = np.unique(positives, return_counts=True)
    bins = np.zeros(len(levels) + 1, dtype=np.int64)
    equal = np.zeros(len(levels), dtype=np.int64)
    for score, mask in pairs():
        negative = score[~mask]
        indices = np.searchsorted(levels, negative, side="left")
        bins += np.bincount(indices, minlength=len(bins))
        below_max = indices < len(levels)
        at_level = indices[below_max]
        ties = at_level[levels[at_level] == negative[below_max]]
        equal += np.bincount(ties, minlength=len(levels))
    less = np.cumsum(bins[:-1]) - equal
    auc = (counts.astype(np.float64) * (less + .5 * equal)).sum() / (total_pos * total_neg)
    tp = np.cumsum(counts[::-1])[::-1]
    fp = total_neg - less
    ap = ((counts / total_pos) * tp / (tp + fp)).sum()
    return {"pixel_auroc": float(auc), "pixel_ap": float(ap)}


def region_metrics(scores, masks, threshold, rois=None):
    tp = fp = fn = hits = lesions = small_hits = small_lesions = 0
    normal_fp = []
    for i, (score, mask) in enumerate(zip(scores, masks)):
        pred = score >= threshold
        if rois is not None:
            pred &= rois[i]
        overlap = int(np.count_nonzero(pred & mask))
        size = int(mask.sum())
        predicted = int(pred.sum())
        tp += overlap
        fp += predicted - overlap
        fn += size - overlap
        if not size:
            area = mask.size if rois is None else int(rois[i].sum())
            if area:
                normal_fp.append(predicted / area)
            continue
        truth, count = connected_components(mask, CONNECTIVITY)
        found, _ = connected_components(pred, CONNECTIVITY)
        lesions += count
        for component in range(1, count + 1):
            inside = truth == component
            area = int(inside.sum())
            overlaps = np.bincount(found[inside])[1:]
            hit = overlaps.size > 0 and overlaps.max() >= math.ceil(.1 * area)
            hits += int(hit)
            if area <= .01 * mask.size:
                small_lesions += 1
                small_hits += int(hit)
    return {
        "dice_micro": 2 * tp / max(2 * tp + fp + fn, 1),
        "lesion_recall": hits / lesions if lesions else None,
        "small_lesion_recall": small_hits / small_lesions if small_lesions else None,
        "normal_fp_area": float(np.mean(normal_fp)) if normal_fp else None,
        "pixels": {"tp": tp, "fp": fp, "fn": fn},
        "counts": {"lesions": lesions, "detected": hits, "small_lesions": small_lesions, "small_detected": small_hits},
        "threshold": float(threshold),
    }


def threshold_candidates(scores, masks, rois):
    values = np.concatenate([score[roi] for score, roi in zip(scores, rois)])
    truth = np.concatenate([mask[roi] for mask, roi in zip(masks, rois)])
    order = np.argsort(-values, kind="stable")
    sorted_values, sorted_truth = values[order], truth[order]
    ties = np.flatnonzero(np.r_[sorted_values[1:] != sorted_values[:-1], True])
    tp = np.cumsum(sorted_truth, dtype=np.int64)[ties]
    dice = 2 * tp / (ties + 1 + sum(int(mask.sum()) for mask in masks))
    normal = np.concatenate([score[roi] for score, mask, roi in zip(scores, masks, rois) if not mask.any()])
    candidates = [
        *np.linspace(.025, .975, 20),
        sorted_values[ties[dice.argmax()]],
        *np.quantile(normal, [.99, .995, .999, 1.]),
        np.nextafter(np.float32(normal.max()), np.float32(np.inf)),
        *np.quantile(values, [.5, .9, .95, .98, .99, .995]),
    ]
    return sorted(set(map(float, candidates)))
