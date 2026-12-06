"""Training, restartable optimizer checkpoints, generation and text evaluation."""
import math
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

from lesion_detector.io import save_checkpoint, sha256
from .data import (BalancedReportDataset, EvidenceDataset, LanguageDataset, SectionedEvidenceDataset, REPORT_SECTIONS,
                   collate_evidence, collate_language, collate_sections, local_path, read_json, weight_path,
                   write_json)
from .model import ReportModel, autocast_context, load_decoder


def make_dataset(rows, cache, tokenizer, config):
    if "section_instructions" in config:
        if config.get("balance_section_loss"):
            raise ValueError("Choose independent section tasks or balanced full-report supervision")
        return SectionedEvidenceDataset(rows, cache, tokenizer, config["section_instructions"],
                                        config["max_report_tokens"],
                                        config.get("instruction_format", "mistral"))
    dataset_class = BalancedReportDataset if config.get("balance_section_loss") else EvidenceDataset
    return dataset_class(
        rows,
        cache,
        tokenizer,
        config["instruction"],
        config["max_report_tokens"],
        config.get("instruction_format", "mistral"),
    )


def make_language_dataset(rows, tokenizer, config):
    return LanguageDataset(
        rows,
        tokenizer,
        config.get("language_instruction", config["instruction"]),
        config["max_report_tokens"],
        config.get("instruction_format", "mistral"),
    )


def decoder_identity(config):
    directory = weight_path(config["language_model_dir"])
    files = sorted(p for p in directory.iterdir()
                   if p.suffix in (".json", ".bin", ".safetensors", ".txt", ".model"))
    return {p.name: sha256(p) for p in files}


def make_optimizer(model, config):
    projection = [p for name, p in model.named_parameters()
                  if p.requires_grad and not name.startswith("lm.")]
    lora = [p for name, p in model.named_parameters()
            if p.requires_grad and name.startswith("lm.") and "lora_" in name]
    groups = []
    if projection:
        groups.append({"params": projection,
                       "lr": config.get("projection_learning_rate", config.get("learning_rate", 1e-4))})
    if lora:
        groups.append({"params": lora,
                       "lr": config.get("lora_learning_rate", config.get("learning_rate", 2e-5))})
    if not groups:
        raise ValueError("No trainable projection or LoRA parameters")
    return torch.optim.AdamW(groups, weight_decay=config.get("weight_decay", 1e-3))


def train(cases, config, cache, output, stage, epochs, batch_size, accumulation, device,
          initialize=None, resume=None):
    if not all(x >= 1 for x in (epochs, batch_size, accumulation)):
        raise ValueError("Epochs, batch size and gradient accumulation must be positive")
    if initialize and resume:
        raise ValueError("Choose initialization or full resume")
    if not any(r["split"] == "train" for r in cases) or not any(r["split"] == "val" for r in cases):
        raise ValueError("Training requires both train and val cases")
    if any(not str(r.get("report", "")).strip() for r in cases if r["split"] in ("train", "val")):
        raise ValueError("Training and validation reports must be nonempty")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    output = local_path(output)
    if output.exists() and not resume and any(output.iterdir()):
        raise FileExistsError(f"Training output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    lm, tokenizer = load_decoder(config, device)
    model = ReportModel(lm, tokenizer, config)
    model.set_stage(stage)
    base_identity = decoder_identity(config)
    language_only = stage == "language"
    if language_only and cache is not None:
        raise ValueError("Language warm-up does not use an evidence cache")
    if not language_only and cache is None:
        raise ValueError("Alignment and joint training require an evidence cache")
    cache_hash = None if language_only else sha256(local_path(cache) / "identity.json")
    from .data import fingerprint
    training_identity = fingerprint({"stage": stage, "cache": cache_hash, "cases": cases})
    loaded = None
    if initialize or resume:
        loaded = torch.load(local_path(resume or initialize), map_location="cpu", weights_only=True)
        if loaded.get("format") != "biomistral-adm-report-v1":
            raise ValueError("Checkpoint is not a BioMistral report adapter")
        experiment_keys = {"section_instructions", "balance_section_loss"}
        shared_init = (initialize and loaded["stage"] == "align" and stage == "joint"
                       and experiment_keys.intersection(config)
                       and loaded["config"] == {k: v for k, v in config.items()
                                               if k not in experiment_keys})
        expanded_init = False
        if initialize and loaded["stage"] == stage == "joint" and config.get("position_dim") == 10:
            parent = read_json(local_path(cache) / "identity.json")
            expanded_init = (parent.get("format") == "adm-dino-biomedclip-five-domain-v1"
                             and parent.get("parent_cache_sha256") == loaded["cache_identity"]
                             and "position_dim" not in loaded["config"]
                             and loaded["config"] == {k: v for k, v in config.items() if k != "position_dim"})
        if ((loaded["config"] != config and not (shared_init or expanded_init))
                or loaded["decoder_identity"] != base_identity):
            raise ValueError("Checkpoint config or BioMistral base differs")
        if resume and loaded["cache_identity"] != cache_hash:
            raise ValueError("Resume evidence cache differs")
        if (initialize and loaded["stage"] != "language" and loaded["cache_identity"] != cache_hash
                and not expanded_init):
            raise ValueError("Initialization evidence cache differs")
        if expanded_init:
            adapter = loaded["adapter"]
            if adapter["position.weight"].shape[1] != 8:
                raise ValueError("The parent report adapter must have eight position features")
            adapter["position.weight"] = torch.nn.functional.pad(adapter["position.weight"], (0, 2))
        model.restore_adapter(loaded["adapter"])
    optimizer = make_optimizer(model, config)
    dataset_factory = ((lambda rows: make_language_dataset(rows, tokenizer, config)) if language_only
                       else (lambda rows: make_dataset(rows, cache, tokenizer, config)))
    if language_only:
        collate = collate_language
    else:
        collate = collate_sections if "section_instructions" in config else collate_evidence
    loaders = {split: DataLoader(
        dataset_factory([r for r in cases if r["split"] == split]),
        batch_size=batch_size, shuffle=split == "train", collate_fn=collate)
        for split in ("train", "val")}
    start, best, history, stale = 0, float("inf"), [], 0
    if resume:
        if loaded["stage"] != stage or loaded["training_identity"] != training_identity:
            raise ValueError("Resume stage or case manifest differs")
        if loaded["batch_size"] != batch_size or loaded["accumulation"] != accumulation:
            raise ValueError("Resume batch and accumulation must match")
        optimizer.load_state_dict(loaded["optimizer"])
        start, best, history = loaded["epoch"], loaded["best"], loaded["history"]
        stale = loaded.get("stale_epochs", 0)
        torch.set_rng_state(loaded["rng"])
        if torch.cuda.is_available() and loaded["cuda_rng"]:
            torch.cuda.set_rng_state_all(loaded["cuda_rng"])
    stopped_early = False
    for epoch in range(start, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, examples = 0., 0
        loader = loaders["train"]
        for index, batch in enumerate(loader):
            group_start = index // accumulation * accumulation
            group_samples = min(accumulation * batch_size, len(loader.dataset) - group_start * batch_size)
            with autocast_context(device):
                loss = model(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            (loss * len(batch["case_id"]) / group_samples).backward()
            total += float(loss.detach()) * len(batch["case_id"])
            examples += len(batch["case_id"])
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if (index + 1) % (4 * accumulation) == 0 or index + 1 == len(loader):
                    print(f"{stage} epoch {epoch + 1}/{epochs}: "
                          f"{examples}/{len(loader.dataset)} examples, "
                          f"train loss {total / examples:.4f}", flush=True)
        model.eval()
        val_total, val_examples = 0., 0
        with torch.no_grad(), autocast_context(device):
            for batch in loaders["val"]:
                value = float(model(batch))
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite validation loss")
                val_total += value * len(batch["case_id"])
                val_examples += len(batch["case_id"])
        val_loss = val_total / val_examples
        history.append({"epoch": epoch + 1, "train_loss": total / examples, "val_loss": val_loss})
        improved = val_loss < best
        best = min(best, val_loss)
        stale = 0 if improved else stale + 1
        state = {"format": "biomistral-adm-report-v1", "config": config, "stage": stage,
                 "decoder_identity": base_identity,
                 "cache_identity": cache_hash, "training_identity": training_identity,
                 "batch_size": batch_size, "accumulation": accumulation,
                 "adapter": model.adapter_state(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch + 1, "best": best, "history": history, "stale_epochs": stale,
                 "rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        save_checkpoint(output / "last.pt", state)
        if improved:
            save_checkpoint(output / "best.pt", {k: v for k, v in state.items() if k != "optimizer"})
        write_json(output / "history.json", history)
        print(history[-1], flush=True)
        patience = int(config.get("early_stopping_patience", 0))
        if patience < 0:
            raise ValueError("early_stopping_patience cannot be negative")
        if patience and stale >= patience:
            print(f"Early stopping after {stale} non-improving epoch(s)", flush=True)
            stopped_early = True
            break
    write_json(output / "status.json", {
        "status": "complete", "stage": stage, "epochs_requested": epochs,
        "epochs_completed": len(history), "early_stopped": stopped_early,
        "best_validation_loss": best,
    })


def generate(cases, checkpoint, cache, output, device, max_new_tokens, resume=False):
    state = torch.load(local_path(checkpoint), map_location="cpu", weights_only=True)
    if state.get("format") != "biomistral-adm-report-v1":
        raise ValueError("Checkpoint is not a BioMistral report adapter")
    if state["cache_identity"] != sha256(local_path(cache) / "identity.json"):
        raise ValueError("Generation evidence differs from training cache")
    config = state["config"]
    if state["decoder_identity"] != decoder_identity(config):
        raise ValueError("BioMistral base files differ from the training checkpoint")
    lm, tokenizer = load_decoder(config, device)
    model = ReportModel(lm, tokenizer, config)
    model.restore_adapter(state["adapter"])
    output = local_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not resume:
        raise FileExistsError(output)
    # Exclude reference reports even from the generation dataset.
    rows = [{k: v for k, v in row.items() if k != "report"} for row in cases]
    dataset = make_dataset(rows, cache, tokenizer, config)
    section_limits = None
    if "section_instructions" in config:
        if max_new_tokens < 2:
            raise ValueError("Two-section generation needs at least two output tokens")
        impression_budget = max(1, max_new_tokens // 4)
        section_limits = {"Findings": max_new_tokens - impression_budget, "Impression": impression_budget}
    completed = set()
    if output.exists():
        import json
        existing = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
        completed = {row["case_id"] for row in existing}
        if len(completed) != len(existing) or not completed <= {row["case_id"] for row in rows}:
            raise ValueError("Existing generation output is duplicated or belongs to another case set")
    mode = "a" if output.exists() else "x"
    with output.open(mode, encoding="utf-8") as file:
        for i in range(len(dataset)):
            if rows[i]["case_id"] in completed:
                continue
            with autocast_context(device):
                item = dataset[i]
                if section_limits is not None:
                    parts = []
                    for section in REPORT_SECTIONS:
                        text = model.generate_report(collate_evidence([item[section]]),
                                                     section_limits[section])
                        text = re.sub(r"^\s*(Findings|Impression)\s*:\s*", "", text, flags=re.I)
                        text = re.split(r"\b(?:Findings|Impression)\s*:", text, maxsplit=1, flags=re.I)[0].strip()
                        parts.append(f"{section}: {text}")
                    report = "\n".join(parts)
                else:
                    report = model.generate_report(collate_evidence([item]), max_new_tokens)
            import json
            file.write(json.dumps({"case_id": rows[i]["case_id"], "prediction": report}, ensure_ascii=False) + "\n")
            file.flush()
            completed.add(rows[i]["case_id"])
            print(f"Generated {len(completed)}/{len(dataset)}", flush=True)


def evaluate(cases, predictions, output):
    import json
    from nltk.translate.bleu_score import corpus_bleu
    from rouge_score.rouge_scorer import RougeScorer
    predicted = [json.loads(s) for s in local_path(predictions).read_text(encoding="utf-8").splitlines() if s.strip()]
    lookup = {r["case_id"]: r["prediction"] for r in predicted}
    if len(lookup) != len(predicted) or set(lookup) != {r["case_id"] for r in cases}:
        raise ValueError("Predictions must match every selected case exactly once")
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    references, hypotheses, rouge = [], [], []
    for row in cases:
        reference = row.get("report", "").strip()
        if not reference:
            raise ValueError("Evaluation requires nonempty reference reports")
        hypothesis = lookup[row["case_id"]]
        references.append([reference.lower().split()])
        hypotheses.append(hypothesis.lower().split())
        rouge.append(scorer.score(reference, hypothesis)["rougeL"].fmeasure)
    metrics = {"count": len(cases), "scale": "0..1", "tokenizer": "lowercase_whitespace",
               "ROUGE-L": float(np.mean(rouge)), "clinical_metrics": "not_computed"}
    for n in range(1, 5):
        metrics[f"BLEU-{n}"] = corpus_bleu(references, hypotheses, weights=tuple([1 / n] * n))
    write_json(local_path(output), metrics)
