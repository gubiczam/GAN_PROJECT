from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import imageio.v2 as imageio
import numpy as np


def build_training_gif(samples_dir: str, output_gif: str, fps: int = 2) -> Path:
    samples = sorted(Path(samples_dir).glob("epoch_*.png"))
    if not samples:
        raise FileNotFoundError(f"No sample PNG files found in: {samples_dir}")

    output_path = Path(output_gif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with cast(Any, imageio.get_writer(str(output_path), mode="I", fps=fps, loop=0)) as writer:
        for sample_path in samples:
            frame = np.asarray(imageio.imread(sample_path))
            writer.append_data(frame)
    return output_path
