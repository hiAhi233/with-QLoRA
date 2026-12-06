"""Case-level data contract. Runtime assets stay inside the project."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3, "ct": 4}


def patient_key(value):
    match = re.match(r"^(BraTS-[^-]+-\d+)(?:-|$)", value)
    return match.group(1) if match else value


def local_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Runtime assets must be inside the project: {value}")
    return path


def weight_path(value):
    """Resolve a model location, allowing an explicitly configured external disk."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else local_path(value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_cases(manifest):
    path = local_path(manifest)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    seen, patients = set(), {}
    for row in rows:
        cid = row["case_id"]
        if not cid or cid in (".", "..") or cid in seen or Path(cid).name != cid or any(c in cid for c in "/\\:"):
            raise ValueError(f"Invalid or repeated case ID: {cid}")
        seen.add(cid)
        if row["split"] not in ("train", "val", "test") or row["modality"] not in ("MRI", "CT"):
            raise ValueError(f"Invalid split or modality: {cid}")
        patient = patient_key(row.get("patient_id", cid))
        if patients.setdefault(patient, row["split"]) != row["split"]:
            raise ValueError(f"Patient spans different splits: {patient}")
        required = {"t1n", "t1c", "t2w", "t2f"} if row["modality"] == "MRI" else {"ct"}
        if set(row["volumes"]) != required:
            raise ValueError(f"Expected sequences {required}: {cid}")
        for value in row["volumes"].values():
            local_path(value).resolve(strict=True)
    if not rows:
        raise ValueError("Empty case manifest")
    return rows


def load_report_cases(manifest):
    """Load report-only rows for language adaptation without requiring images."""
    path = local_path(manifest)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    seen, patients = set(), {}
    for row in rows:
        cid = row["case_id"]
        if not cid or cid in (".", "..") or cid in seen or Path(cid).name != cid or any(c in cid for c in "/\\:"):
            raise ValueError(f"Invalid or repeated case ID: {cid}")
        seen.add(cid)
        if row["split"] not in ("train", "val", "test") or row["modality"] not in ("MRI", "CT"):
            raise ValueError(f"Invalid split or modality: {cid}")
        patient = patient_key(row.get("patient_id", cid))
        if patients.setdefault(patient, row["split"]) != row["split"]:
            raise ValueError(f"Patient spans different splits: {patient}")
        if not isinstance(row.get("report"), str) or not row["report"].strip():
            raise ValueError(f"Missing report: {cid}")
    if not rows:
        raise ValueError("Empty report manifest")
    return rows


def import_radgenome(source, output):
    """Copy images and reference reports into this project once."""
    source, output = Path(source).resolve(strict=True), local_path(output)
    output.mkdir(parents=True, exist_ok=False)
    findings = read_json(source / "reports/global_finding.json")
    impressions = read_json(source / "reports/impression.json")
    splits = read_json(source / "metadata/glioma_case_splits.json")
    rows = []
    for split, ids in splits.items():
        for cid in ids:
            volumes = {}
            for seq in ("t1n", "t1c", "t2w", "t2f"):
                name = f"{cid}-{seq}.nii.gz"
                target = output / "images" / cid / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / "images" / cid / name, target)
                volumes[seq] = target.relative_to(ROOT).as_posix()
            impression = impressions[cid]
            if isinstance(impression, dict):
                impression = impression["impression"]
            if not isinstance(findings[cid], str) or not isinstance(impression, str):
                raise ValueError(f"Unexpected report structure: {cid}")
            rows.append({"case_id": cid, "patient_id": patient_key(cid), "split": split,
                         "modality": "MRI", "volumes": volumes,
                         "report": f"Findings: {findings[cid].strip()}\nImpression: {impression.strip()}"})
    manifest = output / "cases.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    load_cases(manifest)
    return manifest


def import_cases(source, output):
    """Import CT/MRI JSONL with the same case schema and source-relative volumes."""
    source, output = Path(source).resolve(strict=True), local_path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in source.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    for row in rows:
        # Validate identifiers before using them as directory names.
        cid = row["case_id"]
        if not cid or cid in (".", "..") or Path(cid).name != cid or any(c in cid for c in "/\\:"):
            raise ValueError("Invalid case ID")
        required = {"ct"} if row["modality"] == "CT" else {"t1n", "t1c", "t2w", "t2f"}
        if set(row["volumes"]) != required:
            raise ValueError(f"Expected sequences {required}")
        for seq, value in row["volumes"].items():
            target = output / "images" / cid / f"{seq}.nii.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2((source.parent / value).resolve(strict=True), target)
            row["volumes"][seq] = target.relative_to(ROOT).as_posix()
    manifest = output / "cases.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    load_cases(manifest)
    return manifest


class EvidenceDataset(torch.utils.data.Dataset):
    def __init__(self, cases, cache_dir, tokenizer, instruction, max_report_tokens,
                 instruction_format="mistral"):
        self.cases, self.cache_dir = cases, local_path(cache_dir)
        self.tokenizer, self.instruction = tokenizer, instruction
        self.max_report_tokens = max_report_tokens
        self.instruction_format = instruction_format
        if instruction_format not in ("mistral", "plain"):
            raise ValueError(f"Unsupported instruction format: {instruction_format}")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        row = self.cases[index]
        result = self.read_evidence(row)
        result.update(self.encode_task(row, self.instruction, row.get("report", "")))
        return result

    def read_evidence(self, row):
        with np.load(self.cache_dir / f"{row['case_id']}.npz", allow_pickle=False) as data:
            return {key: torch.from_numpy(data[key].copy()).float()
                    for key in ("visual", "semantic", "scores", "positions")}

    def encode_task(self, row, instruction, report):
        result = {}
        modality = row["modality"]
        if row.get("sequence_names"):
            modality += " (" + " and ".join(row["sequence_names"]) + ")"
        prompt = instruction.format(modality=modality)
        if self.instruction_format == "mistral":
            if self.tokenizer.bos_token_id is None:
                raise ValueError("Mistral instruction formatting requires a BOS token")
            result["prompt"] = [self.tokenizer.bos_token_id]
            result["prompt"] += self.tokenizer.encode(
                f"[INST] {prompt}", add_special_tokens=False)
            # Visual and semantic embeddings are inserted before this assistant boundary.
            result["prompt_suffix"] = self.tokenizer.encode(
                " [/INST]\n", add_special_tokens=False)
        else:
            result["prompt"] = self.tokenizer.encode(prompt, add_special_tokens=False)
            result["prompt_suffix"] = []
        result["target"] = self.tokenizer.encode(report, add_special_tokens=False)[:self.max_report_tokens - 1]
        result["target"].append(self.tokenizer.eos_token_id)
        result["case_id"] = row["case_id"]
        return result


REPORT_SECTIONS = ("Findings", "Impression")
REPORT_PATTERN = re.compile(
    r"\s*Findings:\s*(?P<findings>.*?)\s*(?P<heading>Impression:)\s*(?P<impression>.*?)\s*",
    re.I | re.S,
)


def split_report_sections(report):
    match = REPORT_PATTERN.fullmatch(report)
    if match is None or not all(match[name].strip() for name in ("findings", "impression")):
        raise ValueError("Expected nonempty Findings and Impression sections")
    return {name: match[name.lower()] for name in REPORT_SECTIONS}


def impression_token_start(tokenizer, report, target):
    """Get the section boundary without changing tokenization or the target."""
    match = REPORT_PATTERN.fullmatch(report)
    if match is None or not all(match[name].strip() for name in ("findings", "impression")):
        raise ValueError("Section-balanced loss requires both report sections")
    tokenized = tokenizer(report, add_special_tokens=False, return_offsets_mapping=True)
    offsets = tokenized["offset_mapping"][:len(target) - 1]
    if tokenized["input_ids"][:len(target) - 1] != target[:-1]:
        raise ValueError("Section offsets differ from the full report target")
    boundary = next((i for i, (_, end) in enumerate(offsets) if end > match.start("heading")), None)
    if not boundary or offsets[-1][1] <= match.start("impression"):
        raise ValueError("Report token limit truncated the Impression content")
    return boundary


class BalancedReportDataset(EvidenceDataset):
    """A full report target with a loss boundary at the Impression heading."""
    def __getitem__(self, index):
        result = super().__getitem__(index)
        row = self.cases[index]
        if "report" in row:
            result["impression_start"] = impression_token_start(
                self.tokenizer, row["report"], result["target"])
        return result


class SectionedEvidenceDataset(EvidenceDataset):
    """Two independently prompted tasks on the same cached patient evidence."""
    def __init__(self, cases, cache_dir, tokenizer, instructions, max_report_tokens,
                 instruction_format="mistral"):
        if set(instructions) != set(REPORT_SECTIONS):
            raise ValueError("Provide instructions for Findings and Impression")
        super().__init__(cases, cache_dir, tokenizer, None, max_report_tokens, instruction_format)
        self.instructions = instructions

    def __getitem__(self, index):
        row = self.cases[index]
        reference = split_report_sections(row["report"]) if "report" in row else {}
        evidence = self.read_evidence(row)
        return {section: {**evidence, **self.encode_task(row, self.instructions[section], reference.get(section, ""))}
                for section in REPORT_SECTIONS}


class LanguageDataset(torch.utils.data.Dataset):
    """Domain-conditioned report text used only for a short LoRA warm-up."""
    def __init__(self, cases, tokenizer, instruction, max_report_tokens,
                 instruction_format="mistral"):
        self.cases, self.tokenizer = cases, tokenizer
        self.instruction, self.max_report_tokens = instruction, max_report_tokens
        self.instruction_format = instruction_format
        if instruction_format not in ("mistral", "plain"):
            raise ValueError(f"Unsupported instruction format: {instruction_format}")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        row = self.cases[index]
        values = {"modality": row["modality"], "domain": row.get("domain", "medical")}
        prompt = self.instruction.format(**values)
        if self.instruction_format == "mistral":
            if self.tokenizer.bos_token_id is None:
                raise ValueError("Mistral instruction formatting requires a BOS token")
            prompt_ids = [self.tokenizer.bos_token_id]
            prompt_ids += self.tokenizer.encode(
                f"[INST] {prompt} [/INST]\n", add_special_tokens=False)
        else:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        target = self.tokenizer.encode(row["report"], add_special_tokens=False)[:self.max_report_tokens - 1]
        target.append(self.tokenizer.eos_token_id)
        return {"prompt": prompt_ids, "target": target, "case_id": row["case_id"]}


def collate_evidence(items):
    output = {}
    for key in ("visual", "positions"):
        output[key] = torch.nn.utils.rnn.pad_sequence([x[key] for x in items], batch_first=True)
    output["visual_mask"] = torch.arange(output["visual"].shape[1])[None] < torch.tensor(
        [len(x["visual"]) for x in items])[:, None]
    for key in ("semantic", "scores"):
        output[key] = torch.stack([x[key] for x in items])
    for key in ("prompt", "prompt_suffix", "target", "case_id"):
        output[key] = [x[key] for x in items]
    if any("impression_start" in x for x in items):
        output["impression_start"] = [x["impression_start"] for x in items]
    return output


def collate_language(items):
    return {key: [item[key] for item in items] for key in ("prompt", "target", "case_id")}


def collate_sections(items):
    sections = {section: collate_evidence([item[section] for item in items]) for section in REPORT_SECTIONS}
    return {"sections": sections, "case_id": sections["Findings"]["case_id"]}
