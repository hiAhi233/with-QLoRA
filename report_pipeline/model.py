"""Visual/semantic evidence adapters and the BioMistral QLoRA decoder."""
from contextlib import nullcontext

import torch
from torch import nn

from .data import weight_path


MISTRAL_LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def context_limit(lm, config):
    """Use the explicitly validated training window, never the tokenizer sentinel."""
    model_limit = int(lm.config.max_position_embeddings)
    requested = int(config.get("max_context_tokens", model_limit))
    if requested < 1:
        raise ValueError("max_context_tokens must be positive")
    return min(model_limit, requested)


def load_decoder(config, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    path = str(weight_path(config["language_model_dir"]))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("BioMistral tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    kwargs = dict(local_files_only=True, torch_dtype=dtype)
    if config["quantize_4bit"]:
        if not str(device).startswith("cuda"):
            raise ValueError("4-bit QLoRA requires CUDA in this pipeline")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": str(device)}
    lm = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if lm.config.model_type != "mistral":
        raise ValueError("This report backend requires the Mistral architecture used by BioMistral-7B")
    if not config["quantize_4bit"]:
        lm.to(device).requires_grad_(False)
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        lm = prepare_model_for_kbit_training(
            lm, gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = config.get("lora_target_modules", MISTRAL_LORA_TARGETS)
    unsupported = set(targets) - set(MISTRAL_LORA_TARGETS)
    if unsupported:
        raise ValueError(f"Unsupported BioMistral LoRA targets: {sorted(unsupported)}")
    lm = get_peft_model(lm, LoraConfig(
        task_type="CAUSAL_LM",
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config.get("lora_dropout", .1),
        target_modules=list(targets),
        bias="none",
    ))
    lm.config.use_cache = False
    return lm, tokenizer


class ReportModel(nn.Module):
    def __init__(self, lm, tokenizer, config):
        super().__init__()
        self.lm, self.tokenizer, self.config = lm, tokenizer, config
        hidden = lm.config.hidden_size
        projection_hidden = int(config.get("projection_hidden_dim", min(hidden, 1024)))
        if projection_hidden < 1:
            raise ValueError("projection_hidden_dim must be positive")
        self.visual = nn.Sequential(
            nn.LayerNorm(config["visual_dim"]),
            nn.Linear(config["visual_dim"], projection_hidden),
            nn.GELU(),
            nn.Linear(projection_hidden, hidden),
        )
        self.position = nn.Linear(config.get("position_dim", 8), hidden, bias=False)
        self.semantic = nn.Sequential(
            nn.LayerNorm(config["semantic_dim"]),
            nn.Linear(config["semantic_dim"], projection_hidden),
            nn.GELU(),
            nn.Linear(projection_hidden, hidden),
        )
        self.type_embedding = nn.Parameter(torch.empty(2, hidden))
        nn.init.normal_(self.type_embedding, std=.02)
        self.adapter_to(self.lm.get_input_embeddings().weight.device)

    def adapter_to(self, device):
        for module in (self.visual, self.position, self.semantic):
            module.to(device=device, dtype=torch.float32)
        self.type_embedding.data = self.type_embedding.data.to(device=device, dtype=torch.float32)

    def set_stage(self, stage):
        if stage not in ("language", "align", "joint"):
            raise ValueError(f"Unknown training stage: {stage}")
        for name, param in self.lm.named_parameters():
            param.requires_grad_(stage in ("language", "joint") and "lora_" in name)
        for module in (self.visual, self.position, self.semantic):
            module.requires_grad_(stage in ("align", "joint"))
        self.type_embedding.requires_grad_(stage in ("align", "joint"))

    def assemble_language(self, batch, include_targets=True):
        """Assemble text-only warm-up examples without visual evidence tokens."""
        device = self.type_embedding.device
        token_embeddings = self.lm.get_input_embeddings()
        embeddings, labels = [], []
        for prompt_ids, full_target in zip(batch["prompt"], batch["target"]):
            prompt = torch.tensor(prompt_ids, device=device, dtype=torch.long)
            target_ids = full_target if include_targets else []
            target = torch.tensor(target_ids, device=device, dtype=torch.long)
            prefix = token_embeddings(prompt)
            embedding = torch.cat([prefix, token_embeddings(target)])
            if len(embedding) > context_limit(self.lm, self.config):
                raise ValueError("Instruction and report exceed the configured BioMistral context")
            embeddings.append(embedding)
            labels.append(torch.cat([
                torch.full((len(prefix),), -100, device=device, dtype=torch.long), target]))
        attention = torch.arange(max(map(len, embeddings)), device=device)[None] < torch.tensor(
            list(map(len, embeddings)), device=device)[:, None]
        dtype = token_embeddings.weight.dtype
        return {
            "inputs_embeds": nn.utils.rnn.pad_sequence(embeddings, batch_first=True).to(dtype),
            "attention_mask": attention.long(),
            "labels": nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
        }

    def assemble(self, batch, include_targets=True):
        device = self.type_embedding.device
        visual = batch["visual"].to(device)
        mask = batch["visual_mask"].to(device)
        positions = batch["positions"].to(device)
        semantic = batch["semantic"].to(device)
        scores = batch["scores"].to(device)
        vision = self.visual(visual) + self.position(positions) + self.type_embedding[0]
        semantics = (self.semantic(semantic) + self.type_embedding[1]) * scores[..., None]
        suffixes = batch.get("prompt_suffix", [[] for _ in batch["prompt"]])
        embeddings, labels = [], []
        token_embeddings = self.lm.get_input_embeddings()
        for i in range(len(visual)):
            instruction = torch.tensor(batch["prompt"][i], device=device, dtype=torch.long)
            suffix = torch.tensor(suffixes[i], device=device, dtype=torch.long)
            prefix = [token_embeddings(instruction), vision[i, mask[i]]]
            if self.config["use_semantic"]:
                prefix.append(semantics[i])
            prefix.append(token_embeddings(suffix))
            prefix = torch.cat(prefix)
            target_ids = batch["target"][i] if include_targets else []
            target = torch.tensor(target_ids, device=device, dtype=torch.long)
            embedding = torch.cat([prefix, token_embeddings(target)])
            if len(embedding) > context_limit(self.lm, self.config):
                raise ValueError("Evidence prefix and report exceed the configured BioMistral context")
            embeddings.append(embedding)
            labels.append(torch.cat([
                torch.full((len(prefix),), -100, device=device, dtype=torch.long), target]))
        attention = torch.arange(max(map(len, embeddings)), device=device)[None] < torch.tensor(
            list(map(len, embeddings)), device=device)[:, None]
        dtype = token_embeddings.weight.dtype
        return {
            "inputs_embeds": nn.utils.rnn.pad_sequence(embeddings, batch_first=True).to(dtype),
            "attention_mask": attention.long(),
            "labels": nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
        }

    def forward(self, batch):
        if "sections" in batch:
            # Each language-model loss averages its own supervised tokens.
            findings = self(batch["sections"]["Findings"])
            impression = self(batch["sections"]["Impression"])
            return (findings + impression) / 2
        inputs = self.assemble(batch) if "visual" in batch else self.assemble_language(batch)
        if "impression_start" in batch:
            labels = inputs.pop("labels")
            logits = self.lm(**inputs, use_cache=False).logits
            return balanced_report_loss(logits, labels, batch["impression_start"])
        return self.lm(**inputs, use_cache=False).loss

    @torch.inference_mode()
    def generate_report(self, batch, max_new_tokens=256):
        if len(batch["prompt"]) != 1:
            raise ValueError("Generation uses one case per call")
        self.eval()
        inputs = self.assemble(batch, include_targets=False)
        inputs.pop("labels")
        length = inputs["inputs_embeds"].shape[1]
        remaining = context_limit(self.lm, self.config) - length
        if max_new_tokens < 1 or remaining < max_new_tokens:
            raise ValueError("Requested report length exceeds the configured BioMistral context")
        prefix_token = self.tokenizer.bos_token_id
        if prefix_token is None:
            prefix_token = self.tokenizer.eos_token_id
        ids = torch.full(
            (1, length), prefix_token, device=self.type_embedding.device, dtype=torch.long)
        output = self.lm.generate(
            input_ids=ids,
            **inputs,
            use_cache=True,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=4,
            repetition_penalty=1.1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()

    def adapter_state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items()
                if not k.startswith("lm.") or "lora_" in k}

    def restore_adapter(self, state):
        current = self.adapter_state()
        if set(state) != set(current):
            raise ValueError("Adapter checkpoint keys do not match this configuration")
        self.load_state_dict(state, strict=False)


def balanced_report_loss(logits, labels, impression_start):
    """Average Findings and Impression CE per report after the causal shift."""
    supervised = labels.ne(-100)
    target_position = supervised.cumsum(dim=1)[:, 1:] - 1
    boundary = torch.as_tensor(impression_start, device=labels.device)[:, None]
    eligible = supervised[:, 1:]
    findings = eligible & (target_position < boundary)
    impression = eligible & ~findings
    token_loss = nn.functional.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), labels[:, 1:], ignore_index=-100, reduction="none")
    counts = torch.stack((findings.sum(dim=1), impression.sum(dim=1)), dim=1)
    if (counts == 0).any():
        raise ValueError("Section-balanced loss requires supervised tokens in both sections")
    totals = torch.stack(((token_loss * findings).sum(dim=1), (token_loss * impression).sum(dim=1)), dim=1)
    return (totals / counts).mean()


def autocast_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
