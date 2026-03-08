from __future__ import annotations

import csv
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import torch
import torchvision

from gan_project.models import Generator
from gan_project.utils import seed_everything, select_device


def plot_history(history_csv: str, output_png: str) -> Path:
    history_path = Path(history_csv)
    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs: list[int] = []
    d_loss: list[float] = []
    g_loss: list[float] = []
    fid: list[float] = []
    kid: list[float] = []

    with history_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            d_loss.append(float(row["d_loss"]))
            g_loss.append(float(row["g_loss"]))
            fid.append(float(row["fid"]) if row["fid"] else float("nan"))
            kid.append(float(row["kid"]) if row["kid"] else float("nan"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, d_loss, label="D loss", linewidth=2)
    axes[0].plot(epochs, g_loss, label="G loss", linewidth=2)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, fid, label="FID", linewidth=2)
    axes[1].plot(epochs, kid, label="KID", linewidth=2)
    axes[1].set_title("Quality Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Metric value")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def create_latent_interpolation_gif(
    weights_path: str,
    output_gif: str,
    latent_dim: int = 100,
    steps: int = 40,
    rows: int = 4,
    seed: int = 42,
    fps: int = 12,
    device: str = "auto",
) -> Path:
    seed_everything(seed)
    model_path = Path(weights_path)
    output_path = Path(output_gif)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    runtime_device = select_device(device)
    generator = Generator(latent_dim=latent_dim).to(runtime_device)
    state_dict = torch.load(model_path, map_location=runtime_device)
    if isinstance(state_dict, dict) and "generator_state_dict" in state_dict:
        generator.load_state_dict(state_dict["generator_state_dict"])
    else:
        generator.load_state_dict(state_dict)
    generator.eval()

    z_start = torch.randn(rows, latent_dim, device=runtime_device)
    z_end = torch.randn(rows, latent_dim, device=runtime_device)

    frames = []
    with torch.no_grad():
        for step in range(steps):
            alpha = step / max(steps - 1, 1)
            z = (1 - alpha) * z_start + alpha * z_end
            generated = generator(z).detach().cpu()
            grid = torchvision.utils.make_grid(generated, nrow=rows, normalize=True)
            frame = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
            frames.append(frame)

    imageio.mimsave(output_path, frames, fps=fps, loop=0)
    return output_path
