from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio


def build_training_gif(samples_dir: str, output_gif: str, fps: int = 2) -> Path:
    samples = sorted(Path(samples_dir).glob("epoch_*.png"))
    if not samples:
        raise FileNotFoundError(f"No sample PNG files found in: {samples_dir}")

    output_path = Path(output_gif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames = [imageio.imread(p) for p in samples]
    imageio.mimsave(output_path, frames, fps=fps, loop=0)
    return output_path
