"""Predict one standardized 224x224 slice and plot the heatmap."""
import argparse
from pathlib import Path

from lesion_detector.inference import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="A preprocessed grayscale image or a slice NPZ")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    predict(args.image, args.checkpoint, args.output, args.device, args.weights, allow_download=args.allow_download)


if __name__ == "__main__":
    main()
