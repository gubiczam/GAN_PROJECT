                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training losses and FID/KID from history.csv.")
    parser.add_argument("--history", default="outputs/face_dcgan/history.csv", help="Path to history.csv")
    parser.add_argument("--output", default="outputs/face_dcgan/history_plot.png", help="Output PNG path")
    return parser.parse_args()


def main() -> None:
    from gan_project.viz import plot_history

    args = parse_args()
    out = plot_history(args.history, args.output)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
