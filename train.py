"""Train an independent few-shot lesion detector."""
import argparse
import json
from pathlib import Path

from lesion_detector.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/k32.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path, help="Optional local BiomedCLIP checkpoint file")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    train(args.manifest, config, args.output, args.device, args.weights, allow_download=args.allow_download)


if __name__ == "__main__":
    main()
