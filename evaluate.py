"""Evaluate the selected checkpoint on its fixed test split."""
import argparse
from pathlib import Path

from lesion_detector.inference import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--export-maps", action="store_true", help="Save all test score maps and slice index")
    args = parser.parse_args()
    evaluate(args.manifest, args.checkpoint, args.output, args.device, args.weights,
             allow_download=args.allow_download, export_maps=args.export_maps)


if __name__ == "__main__":
    main()
