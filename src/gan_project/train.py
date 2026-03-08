from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from tqdm import tqdm

from gan_project.data import create_imagefolder_dataloader
from gan_project.models import Discriminator, Generator, init_weights
from gan_project.utils import seed_everything, select_device


@dataclass
class TrainConfig:
    data_root: str = "dani_pics"
    output_dir: str = "outputs/face_dcgan"
    image_size: int = 64
    latent_dim: int = 100
    batch_size: int = 16
    epochs: int = 300
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    sample_every: int = 25
    checkpoint_every: int = 100
    num_workers: int = 0
    seed: int = 42
    num_sample_images: int = 16
    device: str = "auto"


def train(config: TrainConfig) -> Path:
    seed_everything(config.seed)
    device = select_device(config.device)

    output_dir = Path(config.output_dir)
    samples_dir = output_dir / "samples"
    checkpoints_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    dataloader, dataset = create_imagefolder_dataloader(
        data_root=config.data_root,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
    )

    generator = Generator(latent_dim=config.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    generator.apply(init_weights)
    discriminator.apply(init_weights)

    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=config.lr, betas=(config.beta1, config.beta2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=config.lr, betas=(config.beta1, config.beta2))

    fixed_noise = torch.randn(config.num_sample_images, config.latent_dim, device=device)
    history_path = output_dir / "history.csv"

    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)} images | classes: {dataset.classes}")
    print(f"Batches per epoch: {len(dataloader)}")

    with history_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "d_loss", "g_loss"])
        writer.writeheader()

        for epoch in range(1, config.epochs + 1):
            d_epoch_loss = 0.0
            g_epoch_loss = 0.0

            progress = tqdm(dataloader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
            for real_images, _ in progress:
                real_images = real_images.to(device)
                batch_size = real_images.size(0)

                valid = torch.ones(batch_size, 1, device=device)
                fake = torch.zeros(batch_size, 1, device=device)

                optimizer_d.zero_grad(set_to_none=True)
                real_loss = criterion(discriminator(real_images), valid)

                z = torch.randn(batch_size, config.latent_dim, device=device)
                fake_images = generator(z)
                fake_loss = criterion(discriminator(fake_images.detach()), fake)

                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                optimizer_d.step()

                optimizer_g.zero_grad(set_to_none=True)
                gen_loss = criterion(discriminator(fake_images), valid)
                gen_loss.backward()
                optimizer_g.step()

                d_epoch_loss += d_loss.item()
                g_epoch_loss += gen_loss.item()
                progress.set_postfix(d_loss=f"{d_loss.item():.4f}", g_loss=f"{gen_loss.item():.4f}")

            d_epoch_loss /= len(dataloader)
            g_epoch_loss /= len(dataloader)
            writer.writerow({"epoch": epoch, "d_loss": d_epoch_loss, "g_loss": g_epoch_loss})

            if epoch % config.sample_every == 0 or epoch in {1, config.epochs}:
                generator.eval()
                with torch.no_grad():
                    sample_images = generator(fixed_noise).detach().cpu()
                grid = torchvision.utils.make_grid(sample_images, nrow=4, normalize=True)
                torchvision.utils.save_image(grid, samples_dir / f"epoch_{epoch:04d}.png")
                generator.train()

            if epoch % config.checkpoint_every == 0 or epoch == config.epochs:
                ckpt = {
                    "epoch": epoch,
                    "generator_state_dict": generator.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "optimizer_g_state_dict": optimizer_g.state_dict(),
                    "optimizer_d_state_dict": optimizer_d.state_dict(),
                    "config": asdict(config),
                }
                torch.save(ckpt, checkpoints_dir / f"epoch_{epoch:04d}.pth")

            print(
                f"[{epoch:04d}/{config.epochs}] "
                f"D loss: {d_epoch_loss:.4f} | G loss: {g_epoch_loss:.4f}"
            )

    final_generator_path = output_dir / "generator_final.pth"
    final_discriminator_path = output_dir / "discriminator_final.pth"
    torch.save(generator.state_dict(), final_generator_path)
    torch.save(discriminator.state_dict(), final_discriminator_path)

    with (output_dir / "train_config.json").open("w") as f:
        json.dump(asdict(config), f, indent=2)

    print(f"Training done. Saved generator to: {final_generator_path}")
    return final_generator_path
