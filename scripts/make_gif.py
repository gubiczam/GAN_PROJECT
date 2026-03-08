                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a training evolution GIF from sample PNG files.")
    parser.add_argument("--samples-dir", default="outputs/face_dcgan/samples", help="Path with epoch_*.png files.")
    parser.add_argument("--output", default="outputs/face_dcgan/training_evolution.gif", help="Output GIF path.")
    parser.add_argument("--fps", type=int, default=2, help="Frames per second.")
    return parser.parse_args()


def main() -> None:
    from gan_project.make_gif import build_training_gif

    args = parse_args()
    out = build_training_gif(args.samples_dir, args.output, fps=args.fps)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
