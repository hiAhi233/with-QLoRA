"""Load the real BioMistral QLoRA stack and run one evidence-conditioned backward pass."""
import argparse
import json

import torch

from report_pipeline.data import (EvidenceDataset, LanguageDataset, collate_evidence,
                                  collate_language, local_path, read_json)
from report_pipeline.model import ReportModel, autocast_context, load_decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/report_biomistral.json")
    parser.add_argument("--cache", default="caches/mri_smoke")
    parser.add_argument("--case-id", default="BraTS-GLI-00291-000")
    parser.add_argument("--modality", choices=("MRI", "CT"), default="MRI")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not str(args.device).startswith("cuda"):
        raise ValueError("The configured real decoder uses 4-bit QLoRA and requires CUDA")

    config = read_json(local_path(args.config))
    lm, tokenizer = load_decoder(config, args.device)
    model = ReportModel(lm, tokenizer, config)
    language_cases = [{"case_id": "language-smoke", "modality": args.modality,
                       "domain": "brain tumor",
                       "report": "Findings: Language smoke test.\nImpression: Smoke test."}]
    language = LanguageDataset(
        language_cases, tokenizer,
        config.get("language_instruction", config["instruction"]),
        min(config["max_report_tokens"], 32), config.get("instruction_format", "mistral"))
    model.set_stage("language")
    with autocast_context(args.device):
        language_loss = model(collate_language([language[0]]))
    language_loss.backward()
    language_gradients = [p.grad for name, p in model.lm.named_parameters()
                          if "lora_" in name and p.grad is not None]
    if not language_gradients or not all(torch.isfinite(g).all() for g in language_gradients):
        raise RuntimeError("BioMistral language-stage LoRA gradients are missing or nonfinite")
    language_gradient_count = len(language_gradients)
    language_loss_value = float(language_loss.detach())
    del language_loss
    del language_gradients
    model.zero_grad(set_to_none=True)
    model.set_stage("joint")
    cases = [{"case_id": args.case_id, "modality": args.modality,
              "report": "Findings: Evidence-conditioned smoke test.\nImpression: Smoke test."}]
    dataset = EvidenceDataset(
        cases,
        args.cache,
        tokenizer,
        config["instruction"],
        min(config["max_report_tokens"], 32),
        config.get("instruction_format", "mistral"),
    )
    batch = collate_evidence([dataset[0]])
    torch.cuda.reset_peak_memory_stats()
    with autocast_context(args.device):
        loss = model(batch)
    loss.backward()
    lora_gradients = [p.grad for name, p in model.lm.named_parameters()
                      if "lora_" in name and p.grad is not None]
    if not lora_gradients or not all(torch.isfinite(g).all() for g in lora_gradients):
        raise RuntimeError("BioMistral LoRA gradients are missing or nonfinite")
    result = {
        "model_type": lm.config.model_type,
        "hidden_size": lm.config.hidden_size,
        "visual_tokens": int(batch["visual_mask"].sum()),
        "semantic_tokens": int(batch["semantic"].shape[1]),
        "loss": float(loss.detach()),
        "language_loss": language_loss_value,
        "language_lora_tensors_with_grad": language_gradient_count,
        "lora_tensors_with_grad": len(lora_gradients),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
