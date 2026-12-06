"""Run with python -m report_pipeline; model weights may use a configured external disk."""
import argparse
import os

from .data import (import_cases, import_radgenome, load_cases, load_report_cases,
                   local_path, weight_path, read_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download open weights into weights/")
    download.add_argument("--model", choices=("dinov2", "biomistral", "biomedclip", "biomedbert", "all"), required=True)
    download.add_argument("--output-dir", help="Exact weight directory for a single model, including an external drive")
    for name in ("import-radgenome", "import-cases"):
        command = commands.add_parser(name)
        command.add_argument("--source", required=True)
        command.add_argument("--output", required=True)
    for name in ("cache", "train", "generate", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--split", choices=("train", "val", "test", "all"), default="all" if name in ("cache", "train") else "test")
        command.add_argument("--output", required=True)
        if name in ("cache", "train"):
            command.add_argument("--config", required=True)
        if name != "cache":
            command.add_argument("--cache-only-manifest", action="store_true",
                                 help="Use a paired report manifest with precomputed imaging evidence")
        if name == "generate":
            command.add_argument("--cache", required=True)
        elif name == "train":
            command.add_argument("--cache")
        if name != "evaluate":
            command.add_argument("--device", default="cuda:0")
        if name in ("cache", "generate"):
            command.add_argument("--limit", type=int, help="Process the first N cases for an explicit smoke run")
        if name == "cache":
            command.add_argument("--localizer-batch", type=int, default=1)
            command.add_argument("--fast-matmul", action="store_true")
        if name == "train":
            command.add_argument("--stage", choices=("language", "align", "joint"), default="joint")
            command.add_argument("--epochs", type=int, default=3)
            command.add_argument("--batch-size", type=int, default=1)
            command.add_argument("--accumulation", type=int, default=16)
            command.add_argument("--initialize")
            command.add_argument("--resume", help="Path to last.pt, including optimizer state")
        if name == "generate":
            command.add_argument("--checkpoint", required=True)
            command.add_argument("--max-new-tokens", type=int, default=256)
            command.add_argument("--resume", action="store_true", help="Append only missing case predictions")
        if name == "evaluate":
            command.add_argument("--predictions", required=True)
    args = parser.parse_args()
    if args.command == "download":
        import fnmatch
        import shutil
        from huggingface_hub import HfApi, snapshot_download
        from .data import write_json
        from lesion_detector.io import sha256
        if args.output_dir and args.model == "all":
            parser.error("--output-dir requires a single --model")
        models = {"dinov2": "facebook/dinov2-base", "biomistral": "BioMistral/BioMistral-7B",
                  "biomedclip": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                  "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"}
        for name, repo in models.items():
            if args.model in (name, "all"):
                patterns = ["*.json", "*.txt", "*.safetensors", "*.model", "merges.txt", "vocab.json", "pytorch_model.bin"]
                if name == "biomedclip":
                    patterns = ["open_clip_config.json", "open_clip_pytorch_model.bin"]
                if name == "biomedbert":
                    patterns = ["config.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"]
                info = HfApi().model_info(repo, files_metadata=True)
                files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
                if any(f.rfilename.endswith(".safetensors") for f in files):
                    patterns = [p for p in patterns if p != "pytorch_model.bin"]
                    files = [f for f in files if f.rfilename != "pytorch_model.bin"]
                directory = weight_path(args.output_dir) if args.output_dir else local_path(f"weights/{name}")
                directory.mkdir(parents=True, exist_ok=True)
                required = sum((f.size or 0) for f in files
                               if not (directory / f.rfilename).exists()
                               or (directory / f.rfilename).stat().st_size != f.size)
                if shutil.disk_usage(directory).free < required + 512 * 1024**2:
                    raise OSError(f"Need {required / 1e9:.2f} GB plus 0.5 GB free in {directory}")
                snapshot_download(repo, revision=info.sha, local_dir=str(directory), allow_patterns=patterns)
                hashes = {}
                for file in files:
                    path = directory / file.rfilename
                    if not path.is_file() or path.stat().st_size != file.size:
                        raise OSError(f"Downloaded file size mismatch: {path}")
                    actual = sha256(path)
                    expected = file.lfs.sha256 if file.lfs else None
                    if expected and actual != expected:
                        raise OSError(f"Downloaded file SHA256 mismatch: {path}")
                    hashes[file.rfilename] = actual
                write_json(directory / "download_manifest.json", {"repo": repo, "revision": info.sha,
                           "files": {f.rfilename: f.size for f in files}, "sha256": hashes})
                print(f"Verified weights: {directory}", flush=True)
        return
    if args.command.startswith("import-"):
        importer = import_radgenome if args.command == "import-radgenome" else import_cases
        print(importer(args.source, args.output))
        return
    # Source imports and downloads above may access external locations; runtime is local/offline.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if getattr(args, "cache_only_manifest", False) or (args.command == "train" and args.stage == "language"):
        cases = load_report_cases(args.manifest)
    else:
        cases = load_cases(args.manifest)
    cases = [r for r in cases if args.split == "all" or r["split"] == args.split]
    if getattr(args, "limit", None) is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("The selected split is empty")
    if args.command == "cache":
        import torch
        from .cache import build_cache
        if args.localizer_batch < 1:
            parser.error("--localizer-batch must be positive")
        if args.fast_matmul:
            torch.set_float32_matmul_precision("high")
        config = read_json(local_path(args.config))
        concepts = read_json(local_path(config["concept_file"]))["concepts"]
        build_cache(cases, config, concepts, args.output, args.device, args.localizer_batch)
    elif args.command == "train":
        from .runner import train
        if args.stage != "language" and not args.cache:
            parser.error("--cache is required for align and joint training")
        if args.stage == "language" and args.cache:
            parser.error("language training must not use --cache")
        train(cases, read_json(local_path(args.config)), args.cache, args.output, args.stage, args.epochs,
              args.batch_size, args.accumulation, args.device, args.initialize, args.resume)
    elif args.command == "generate":
        from .runner import generate
        generate(cases, args.checkpoint, args.cache, args.output, args.device,
                 args.max_new_tokens, args.resume)
    else:
        from .runner import evaluate
        evaluate(cases, args.predictions, args.output)


if __name__ == "__main__":
    main()
