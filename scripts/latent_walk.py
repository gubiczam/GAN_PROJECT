                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create latent interpolation GIF from trained generator.")
    parser.add_argument("--weights", required=True, help="Path to generator weights (.pth)")
    parser.add_argument("--output", default="outputs/face_dcgan/latent_walk.gif", help="Output GIF path")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector size")
    parser.add_argument("--steps", type=int, default=40, help="Number of interpolation steps")
    parser.add_argument("--rows", type=int, default=4, help="Number of interpolation rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fps", type=int, default=12, help="GIF FPS")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def main() -> None:
    from gan_project.viz import create_latent_interpolation_gif

    args = parse_args()
    out = create_latent_interpolation_gif(
        weights_path=args.weights,
        output_gif=args.output,
        latent_dim=args.latent_dim,
        steps=args.steps,
        rows=args.rows,
        seed=args.seed,
        fps=args.fps,
        device=args.device,
    )
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
