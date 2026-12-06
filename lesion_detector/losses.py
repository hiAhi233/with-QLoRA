"""Objectives for the reference, lesion and foreground heads."""
import torch
from torch.nn import functional as F

EPS = 1e-6


def reference_loss(logits, target):
    roi = target["roi"]
    z = logits[roi]
    y = target["hard"][roi].float()
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(5.))
    p = z.sigmoid()
    dice = 1 - (2 * (p * y).sum() + EPS) / (p.sum() + y.sum() + EPS)
    return .5 * bce + .5 * dice


def hard_pixel_mean(values, fraction):
    count = max(1, int(values.numel() * fraction))
    return .5 * values.mean() + .5 * values.topk(count).values.mean()


def mean_or_zero(values, reference):
    return torch.stack(values).mean() if values else reference.sum() * 0


def lesion_loss(logits, target):
    z = logits.float()
    p = z.sigmoid()
    soft, hard, roi, weights = (target[k] for k in ("soft", "hard", "roi", "lesion_weights"))

    def sum_pixels(x):
        return x.flatten(1).sum(1)

    positive = hard.flatten(1).any(1)
    focal = -.75 * soft * (1 - p).square() * F.logsigmoid(z) - .25 * (1 - soft) * p.square() * F.logsigmoid(-z)
    pixel = sum_pixels(focal * roi) / sum_pixels(roi)
    truth, prob = soft * roi, p * roi
    dice = 1 - (2 * sum_pixels(truth * prob) + EPS) / (sum_pixels(truth) + sum_pixels(prob) + EPS)
    coverage = sum_pixels((1 - p) * weights * roi) / sum_pixels(weights * roi).clamp_min(EPS)
    boundary = torch.zeros_like(pixel)
    for axis in (-1, -2):
        length = roi.size(axis) - 1
        valid = roi.narrow(axis, 0, length) & roi.narrow(axis, 1, length)
        error = (p.diff(dim=axis) - soft.diff(dim=axis)).abs()
        boundary += sum_pixels(error * valid) / sum_pixels(valid).clamp_min(1)

    zero = z.sum() * 0
    pos = (pixel + dice + .05 * boundary + .5 * coverage)[positive].mean() if positive.any() else zero
    neg = mean_or_zero([hard_pixel_mean(focal[i][roi[i]], .05) for i in torch.where(~positive)[0]], z)
    return pos + .25 * neg


def foreground_regions(roi, lesion, margin=2):
    size = 2 * margin + 1
    padded = F.pad(roi[:, None].float(), (margin,) * 4, value=0)
    eroded = (1 - F.max_pool2d(1 - padded, size, stride=1))[:, 0].bool()
    dilated = F.max_pool2d((roi | lesion)[:, None].float(), size, stride=1, padding=margin)[:, 0].bool()
    return eroded | lesion, ~dilated


def foreground_loss(logits, target):
    z = logits.float()
    lesion = target["hard"] | (target["soft"] > 0)
    pos, neg = foreground_regions(target["roi"], lesion)
    positive, background, retain = [], [], []
    for i, plane in enumerate(z):
        if pos[i].any():
            positive.append(F.softplus(-plane[pos[i]]).mean())
        if neg[i].any():
            background.append(hard_pixel_mean(F.softplus(plane[neg[i]]), .5))
        if lesion[i].any():
            values = F.softplus(-plane[lesion[i]])
            weights = target["lesion_weights"][i][lesion[i]]
            weights = torch.where(weights > 0, weights, torch.ones_like(weights))
            retain.append((values * weights).sum() / weights.sum())
    return mean_or_zero(positive, z) + mean_or_zero(background, z) + 2 * mean_or_zero(retain, z)
