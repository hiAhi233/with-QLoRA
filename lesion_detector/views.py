"""Fixed views shared by validation, testing, and single-image inference."""
import torch
from torch.nn import functional as F

SIZE = 224
MEAN = (.48145466, .4578275, .40821073)
STD = (.26862954, .26130258, .27577711)


def view_boxes(crop=144):
    if not 0 < crop < SIZE:
        raise ValueError("Crop must be smaller than the full grid")
    offset = SIZE - crop
    return [(0, 0, SIZE, SIZE)] + [
        (y, x, y + crop, x + crop) for y in (0, offset) for x in (0, offset)
    ]


def image_views(image, crop=144, *, global_only=False):
    mono = torch.from_numpy(image.copy()).float() / 255
    boxes = view_boxes(crop)[:1] if global_only else view_boxes(crop)
    views = []
    for y0, x0, y1, x1 in boxes:
        patch = mono[y0:y1, x0:x1]
        if patch.shape != (SIZE, SIZE):
            patch = F.interpolate(patch[None, None], (SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
        views.append(patch.expand(3, -1, -1))
    return (torch.stack(views) - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]


def combine_views(maps, crop=144):
    boxes = view_boxes(crop)
    if tuple(maps.shape[-3:]) != (len(boxes), SIZE, SIZE):
        raise ValueError("Expected 5 score maps at 224x224")
    global_map = maps[..., 0, :, :]
    result = torch.zeros_like(global_map)
    coverage = maps.new_zeros((SIZE, SIZE))
    taper = torch.hann_window(crop, periodic=False, device=maps.device, dtype=maps.dtype).clamp_min(.1)
    weights = taper[:, None] * taper[None, :]
    for i, (y0, x0, y1, x1) in enumerate(boxes[1:], 1):
        score = maps[..., i, :, :].reshape(-1, 1, SIZE, SIZE)
        tile = F.interpolate(score, (crop, crop), mode="bilinear", align_corners=False)
        result[..., y0:y1, x0:x1] += tile.reshape(*global_map.shape[:-2], crop, crop) * weights
        coverage[y0:y1, x0:x1] += weights
    if not (coverage > 0).all():
        raise ValueError("Local views do not fully cover the original image")
    return global_map, result / coverage


def fuse_views(maps, alpha, crop=144):
    if alpha == 0:
        return maps[..., 0, :, :]
    global_map, local_map = combine_views(maps, crop)
    return (1 - alpha) * global_map + alpha * local_map
