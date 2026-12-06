"""Frozen pretrained encoders, loaded exclusively from project-local weights."""
import copy

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .data import local_path, read_json


class BiomedSemantics(nn.Module):
    def __init__(self, weights_dir, bert_dir, concepts, device):
        super().__init__()
        import open_clip
        weights_dir, bert_dir = local_path(weights_dir), local_path(bert_dir)
        config = copy.deepcopy(read_json(weights_dir / "open_clip_config.json")["model_cfg"])
        config["text_cfg"].update(hf_model_name=str(bert_dir), hf_tokenizer_name=str(bert_dir))
        open_clip.factory._MODEL_CONFIGS["local_biomedclip"] = config
        self.model = open_clip.create_model("local_biomedclip", pretrained_hf=False)
        open_clip.load_checkpoint(self.model, str(weights_dir / "open_clip_pytorch_model.bin"))
        self.model.to(device).eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer("local_biomedclip")
        self.concepts = concepts
        positives, negatives = [], []
        with torch.inference_mode():
            for concept in concepts:
                pair = []
                for key in ("positive", "negative"):
                    text = self.tokenizer(concept[key]).to(device)
                    embeddings = self.model.encode_text(text, normalize=True)
                    pair.append(F.normalize(embeddings.mean(0), dim=0))
                positives.append(pair[0])
                negatives.append(pair[1])
        self.register_buffer("positive", torch.stack(positives))
        self.register_buffer("negative", torch.stack(negatives))

    @torch.inference_mode()
    def forward(self, images):
        pixels = torch.tensor(np.stack(images).copy(), device=self.positive.device).float() / 255
        pixels = pixels[:, None].expand(-1, 3, -1, -1)
        mean = pixels.new_tensor([.48145466, .4578275, .40821073])[None, :, None, None]
        std = pixels.new_tensor([.26862954, .26130258, .27577711])[None, :, None, None]
        features = self.model.encode_image((pixels - mean) / std, normalize=True)
        # Independent positive/negative comparisons preserve multi-label findings.
        margins = features @ (self.positive - self.negative).T
        scores = (self.model.logit_scale.exp().clamp(max=100) * margins).sigmoid().mean(0)
        return self.positive, scores


class DinoEncoder(nn.Module):
    def __init__(self, weights_dir, device, grid=3):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel
        path = str(local_path(weights_dir))
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval().requires_grad_(False)
        self.grid = grid

    @torch.inference_mode()
    def forward(self, images):
        device = next(self.model.parameters()).device
        inputs = self.processor(images=[Image.fromarray(x).convert("RGB") for x in images], return_tensors="pt").to(device)
        tokens = self.model(**inputs).last_hidden_state[:, 1:]
        side = int(tokens.shape[1] ** .5)
        if side * side != tokens.shape[1]:
            raise ValueError("DINOv2 patch grid must be square")
        patches = tokens.transpose(1, 2).reshape(len(images), -1, side, side)
        return F.adaptive_avg_pool2d(patches, (self.grid, self.grid)).flatten(2).transpose(1, 2)
