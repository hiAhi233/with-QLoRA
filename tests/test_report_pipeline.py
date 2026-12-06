"""Regression checks for prefix supervision, QLoRA targets and generation."""
import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from report_pipeline.cache import adm_enhance
from report_pipeline.data import (collate_evidence, collate_language, collate_sections, local_path,
                                  patient_key, split_report_sections)
from report_pipeline.model import ReportModel, balanced_report_loss


class ToyTokenizer:
    eos_token_id = 2
    pad_token_id = 2
    bos_token_id = 1

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(str(int(t)) for t in tokens if int(t) > 2)


class ReportIntegrationTests(unittest.TestCase):
    def setUp(self):
        from transformers import MistralConfig, MistralForCausalLM
        from peft import LoraConfig, get_peft_model
        torch.set_num_threads(2)
        torch.manual_seed(4)
        lm = MistralForCausalLM(MistralConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64, sliding_window=64, vocab_size=32,
            bos_token_id=1, eos_token_id=2, pad_token_id=2))
        lm = get_peft_model(lm, LoraConfig(task_type="CAUSAL_LM", r=2,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                            "gate_proj", "up_proj", "down_proj"]))
        self.config = {"visual_dim": 8, "semantic_dim": 6, "projection_hidden_dim": 16,
                       "max_context_tokens": 64, "use_semantic": True}
        self.model = ReportModel(lm, ToyTokenizer(), self.config)
        self.items = [{"visual": torch.randn(4 + i, 8), "positions": torch.randn(4 + i, 8),
                       "semantic": torch.randn(3, 6), "scores": torch.rand(3),
                       "prompt": [5, 6], "prompt_suffix": [9],
                       "target": [7, 8, 2], "case_id": str(i)} for i in range(2)]

    def test_prefix_mask_padding_and_gradients(self):
        batch = collate_evidence(self.items)
        assembled = self.model.assemble(batch)
        self.assertEqual(assembled["labels"].shape, (2, 14))
        self.assertTrue((assembled["labels"][0, :10] == -100).all())
        self.assertEqual(int(assembled["labels"][0, -1]), -100)
        self.assertEqual(int(assembled["attention_mask"][0, -1]), 0)
        self.model.set_stage("align")
        loss = self.model(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(self.model.visual[1].weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in self.model.lm.parameters()))

    def test_balanced_full_report_matches_manual_shifted_cross_entropy(self):
        labels = torch.tensor([[-100, -100, 1, 2, 3, 0, -100],
                               [-100, 3, 1, 0, 2, 3, 0]])
        logits = torch.randn(2, 7, 4, requires_grad=True)
        ce = torch.nn.functional.cross_entropy
        expected = (ce(logits[0, 1:4], labels[0, 2:5]) + ce(logits[0, 4:5], labels[0, 5:6])
                    + ce(logits[1, 0:2], labels[1, 1:3]) + ce(logits[1, 2:6], labels[1, 3:7])) / 4
        value = balanced_report_loss(logits, labels, [3, 2])
        torch.testing.assert_close(value, expected)
        value.backward()
        self.assertFalse(logits.grad[0, 0].any())
        self.assertFalse(logits.grad[0, 5:].any())
        self.assertGreater(float(logits.grad[0, 4].abs().sum()), 0)
        self.model.set_stage("joint")
        item = {**self.items[0], "impression_start": 2}
        self.model(collate_evidence([item])).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in self.model.lm.named_parameters() if "lora_" in n))

    def test_joint_gradients_and_adapter_roundtrip(self):
        self.model.set_stage("joint")
        self.model(collate_evidence(self.items)).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in self.model.lm.named_parameters() if "lora_" in n))
        state = {k: v.clone() for k, v in self.model.adapter_state().items()}
        self.model.restore_adapter(state)
        self.assertTrue(all(not p.requires_grad for n, p in self.model.lm.named_parameters() if "lora_" not in n))

    def test_section_tasks_average_losses_independent_of_target_length(self):
        item = self.items[0]
        tasks = {"Findings": item, "Impression": {**item, "prompt": [10, 11], "target": [12, 2]}}
        batch = collate_sections([tasks])
        self.model.set_stage("joint")
        self.model.eval()
        expected = (
            self.model(collate_evidence([tasks["Findings"]]))
            + self.model(collate_evidence([tasks["Impression"]]))
        ) / 2
        loss = self.model(batch)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in self.model.lm.named_parameters() if "lora_" in n))
        self.assertEqual(split_report_sections("Findings: one\nImpression: two"),
                         {"Findings": "one", "Impression": "two"})

    def test_language_stage_updates_only_lora(self):
        self.model.set_stage("language")
        batch = collate_language([
            {"prompt": [1, 5, 6], "target": [7, 8, 2], "case_id": "language"}
        ])
        loss = self.model(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in self.model.lm.named_parameters() if "lora_" in n))
        self.assertTrue(all(p.grad is None for p in self.model.visual.parameters()))

    def test_generation_excludes_targets_and_uses_evidence(self):
        batch = collate_evidence(self.items[:1])
        first = self.model.assemble(batch, False)["inputs_embeds"].detach()
        batch["target"] = [[10, 11, 12]]
        second = self.model.assemble(batch, False)["inputs_embeds"].detach()
        self.assertTrue(torch.equal(first, second))
        batch["visual"] += 5
        changed = self.model.assemble(batch, False)["inputs_embeds"].detach()
        # Position-dependent perturbation survives LayerNorm.
        batch["visual"][..., 0] += 3
        changed = self.model.assemble(batch, False)["inputs_embeds"].detach()
        self.assertFalse(torch.allclose(first, changed))
        self.assertIsInstance(self.model.generate_report(batch, max_new_tokens=4), str)

    def test_adm_fallback_and_context_limit(self):
        image = np.full((224, 224), 200, dtype=np.uint8)
        self.assertTrue(np.array_equal(image, adm_enhance(image, np.zeros_like(image), .4, .5)))
        heat = np.zeros((224, 224), dtype=np.float32)
        heat[100:120, 100:120] = 1
        enhanced = adm_enhance(image, heat, .4, .5)
        self.assertEqual(int(enhanced[0, 0]), 80)
        self.assertEqual(int(enhanced[110, 110]), 200)
        with self.assertRaises(ValueError):
            local_path("../other_project/model.bin")
        self.assertEqual(patient_key("BraTS-GLI-00520-000"), patient_key("BraTS-GLI-00520"))
        batch = collate_evidence(self.items[:1])
        with self.assertRaises(ValueError):
            self.model.generate_report(batch, max_new_tokens=60)

    def test_train_resume_generate_entrypoints(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        from report_pipeline.data import ROOT, write_json, read_json
        from report_pipeline.runner import train, generate, evaluate
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="test_report_") as directory:
            root = Path(directory)
            backend = Tokenizer(WordLevel({"[UNK]": 0, "[BOS]": 1, "[EOS]": 2,
                                          "Findings": 3, "normal": 4, "MRI": 5, "Report": 6}, unk_token="[UNK]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                               bos_token="[BOS]", eos_token="[EOS]", pad_token="[EOS]")
            tokenizer.save_pretrained(root / "base")
            # Save a clean Mistral model, without LoRA wrappers, for the actual loader.
            from transformers import MistralForCausalLM
            MistralForCausalLM(self.model.lm.config).save_pretrained(root / "base")
            config = {**self.config, "language_model_dir": str((root / "base").relative_to(ROOT)),
                      "quantize_4bit": False, "lora_r": 2, "lora_alpha": 4,
                      "lora_dropout": .1,
                      "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"],
                      "instruction_format": "mistral", "instruction": "Report {modality}",
                      "max_report_tokens": 8, "projection_learning_rate": .001,
                      "lora_learning_rate": .0002, "weight_decay": .001}
            cache = root / "cache"
            cache.mkdir()
            write_json(cache / "identity.json", {"test_only": True})
            cases = []
            for i, split in enumerate(("train", "train", "val", "test")):
                cases.append({"case_id": str(i), "split": split, "modality": "MRI", "report": "Findings normal"})
                item = self.items[i % 2]
                np.savez(cache / f"{i}.npz", **{k: item[k].numpy() for k in ("visual", "positions", "semantic", "scores")})
            args = dict(cases=cases, config=config, cache=str(cache), output=str(root / "run"),
                        stage="joint", epochs=1, batch_size=1, accumulation=2, device="cpu")
            train(**args)
            args.update(epochs=2, resume=str(root / "run/last.pt"))
            train(**args)
            self.assertEqual(len(read_json(root / "run/history.json")), 2)
            generate(cases[-1:], root / "run/best.pt", cache, root / "predictions.jsonl", "cpu", 4)
            evaluate(cases[-1:], root / "predictions.jsonl", root / "metrics.json")
            self.assertEqual(read_json(root / "metrics.json")["count"], 1)
            if torch.cuda.is_available():
                from report_pipeline.model import load_decoder, autocast_context
                config["quantize_4bit"] = True
                lm, tok = load_decoder(config, "cuda:0")
                model = ReportModel(lm, tok, config)
                model.set_stage("joint")
                with autocast_context("cuda:0"):
                    loss = model(collate_evidence(self.items[:1]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None for n, p in model.lm.named_parameters() if "lora_" in n))


if __name__ == "__main__":
    unittest.main()
