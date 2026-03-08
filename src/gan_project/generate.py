from __future__ import annotations

from pathlib import Path

import torch
import torchvision

from gan_project.models import Generator
from gan_project.utils import seed_everything, select_device


def generate_grid(
    weights_path: str | Path,
    output_path: str | Path,
    latent_dim: int = 100,
    num_images: int = 16,
    seed: int = 42,
    nrow: int = 4,
    device: str = "auto",
) -> Path:
    seed_everything(seed)
    model_path = Path(weights_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    runtime_device = select_device(device)

    if not model_path.exists():
        raise FileNotFoundError(f"Missing weights file: {model_path}")

    generator = Generator(latent_dim=latent_dim).to(runtime_device)
    state_dict = torch.load(model_path, map_location=runtime_device)

    if isinstance(state_dict, dict) and "generator_state_dict" in state_dict:
        generator.load_state_dict(state_dict["generator_state_dict"])
    else:
        generator.load_state_dict(state_dict)

    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_images, latent_dim, device=runtime_device)
        generated = generator(z).detach().cpu()

    grid = torchvision.utils.make_grid(generated, nrow=nrow, normalize=True)
    torchvision.utils.save_image(grid, output_file)
    return output_file
