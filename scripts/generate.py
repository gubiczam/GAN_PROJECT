                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a grid of images from a trained GAN generator.")
    parser.add_argument("--weights", required=True, help="Path to generator weights (.pth).")
    parser.add_argument("--output", default="outputs/generated_grid.png", help="Output PNG path.")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector size.")
    parser.add_argument("--num-images", type=int, default=16, help="Number of generated images.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--nrow", type=int, default=4, help="Images per row in the grid.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def main() -> None:
    from gan_project.generate import generate_grid

    args = parse_args()
    out = generate_grid(
        weights_path=args.weights,
        output_path=args.output,
        latent_dim=args.latent_dim,
        num_images=args.num_images,
        seed=args.seed,
        nrow=args.nrow,
        device=args.device,
    )
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
