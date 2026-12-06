"""Frozen visual backbone and independent lesion/foreground heads."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .io import sha256

MODEL_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODEL_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
WEIGHTS_NAME = "open_clip_pytorch_model.bin"
PATCH_LAYERS = (5, 8, 11)
FORMAT = "lesion-detector-v1"


def backbone_weights(path=None, *, allow_download=False):
    if path is not None:
        return Path(path).resolve(strict=True)
    directory = Path(__file__).resolve().parents[1] / "weights" / "biomedclip"
    local = directory / WEIGHTS_NAME
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(
            MODEL_ID, WEIGHTS_NAME, revision=MODEL_REVISION, local_files_only=not allow_download,
            local_dir=directory
        ))
    except OSError as exc:
        raise RuntimeError("BiomedCLIP weights missing. Use --weights FILE or --allow-download.") from exc


class FrozenEncoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        from open_clip.timm_model import TimmModel
        self.visual = TimmModel("vit_base_patch16_224", embed_dim=512, image_size=224, pool="", proj="linear")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if "state_dict" in state:
            state = state["state_dict"]
        visual_state = {key.removeprefix("visual."): value for key, value in state.items() if key.startswith("visual.")}
        self.visual.load_state_dict(visual_state, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        _, levels = self.visual.trunk.forward_intermediates(
            images, indices=list(PATCH_LAYERS), norm=True, output_fmt="NLC"
        )
        features = torch.stack([self.visual.head(tokens) for tokens in levels], dim=1)
        if features.shape[1:] != (3, 196, 512):
            raise ValueError(f"Unexpected feature shape: {tuple(features.shape)}")
        grid = F.normalize(features, dim=-1).permute(0, 1, 3, 2).reshape(len(images), 3, 512, 14, 14)
        # The heads were calibrated on contiguous feature grids. Keep the
        # layout identical for support, validation, and single-image inference.
        return grid.contiguous()


class LesionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(512, 128, 1) for _ in PATCH_LAYERS])
        self.decoder = nn.Sequential(
            nn.Conv2d(384, 256, 3, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv2d(256, 64, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, features):
        x = torch.cat([layer(features[:, i]) for i, layer in enumerate(self.projections)], dim=1)
        return F.interpolate(self.decoder(x), size=(224, 224), mode="bilinear", align_corners=False)[:, 0]


class ForegroundHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(512, 32, 1) for _ in PATCH_LAYERS])
        self.decoder = nn.Sequential(
            nn.Conv2d(96, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, features):
        x = torch.cat([layer(features[:, i]) for i, layer in enumerate(self.projections)], dim=1)
        return F.interpolate(self.decoder(x), size=(224, 224), mode="bilinear", align_corners=False)[:, 0]


class DetectorHeads(nn.Module):
    def __init__(self, lesion_state):
        super().__init__()
        self.lesion = LesionHead()
        self.lesion.load_state_dict(lesion_state, strict=True)
        self.lesion.requires_grad_(False)
        self.foreground = ForegroundHead()
        self.lesion.eval()

    def train(self, mode=True):
        super().train(mode)
        self.lesion.eval()
        return self

    def forward(self, features):
        features = features.detach()
        with torch.no_grad():
            lesion = self.lesion(features).sigmoid()
        foreground = self.foreground(features).sigmoid()
        return lesion, foreground, lesion * foreground


def load_detector(checkpoint_path, device, weights_path=None, *, allow_download=False):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT or checkpoint.get("backbone_id") != MODEL_ID:
        raise ValueError("Unsupported detector checkpoint")
    weights = backbone_weights(weights_path, allow_download=allow_download)
    if sha256(weights) != checkpoint["backbone_sha256"]:
        raise ValueError("Checkpoint requires a different BiomedCLIP weight file")
    encoder = FrozenEncoder(weights).to(device)
    heads = DetectorHeads(checkpoint["lesion"])
    heads.foreground.load_state_dict(checkpoint["foreground"], strict=True)
    return checkpoint, encoder, heads.to(device).eval()
