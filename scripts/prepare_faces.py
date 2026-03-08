                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare aligned/cropped face dataset for GAN training.")
    parser.add_argument("--input-root", default="dani_pics", help="Input ImageFolder root.")
    parser.add_argument("--output-root", default="data/processed_faces", help="Output ImageFolder root.")
    parser.add_argument("--image-size", type=int, default=64, help="Output square size.")
    parser.add_argument("--no-align", action="store_true", help="Disable MTCNN face alignment.")
    parser.add_argument("--augment-copies", type=int, default=0, help="Extra augmented copies per image.")
    parser.add_argument("--color-jitter-strength", type=float, default=0.05, help="Augmentation color jitter strength.")
    return parser.parse_args()


def main() -> None:
    from gan_project.preprocess import prepare_faces_dataset

    args = parse_args()
    stats = prepare_faces_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        image_size=args.image_size,
        align_faces=not args.no_align,
        augment_copies=args.augment_copies,
        color_jitter_strength=args.color_jitter_strength,
    )
    print("Dataset prepared.")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
