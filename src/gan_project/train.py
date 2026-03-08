from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from tqdm import tqdm

from gan_project.data import create_imagefolder_dataloader
from gan_project.metrics import InceptionFeatureExtractor, MetricResult, evaluate_fid_kid
from gan_project.models import Discriminator, Generator, init_weights
from gan_project.utils import seed_everything, select_device


@dataclass
class TrainConfig:
    data_root: str = "data/processed_faces"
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
    eval_every: int = 25
    eval_num_images: int = 256
    eval_batch_size: int = 32
    metrics_enabled: bool = True
    strict_metrics: bool = False
    num_workers: int = 0
    seed: int = 42
    num_sample_images: int = 16
    device: str = "auto"
    label_smoothing: float = 0.9
    label_noise: float = 0.0
    fake_label_value: float = 0.0
    d_weight_decay: float = 1e-5
    g_weight_decay: float = 1e-6
    grad_clip_norm: float = 0.0
    instance_noise_std: float = 0.02
    hflip_prob: float = 0.5
    color_jitter_strength: float = 0.05


def _build_soft_labels(
    batch_size: int,
    real_target: float,
    fake_target: float,
    label_noise: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = torch.full((batch_size, 1), real_target, device=device)
    fake = torch.full((batch_size, 1), fake_target, device=device)
    if label_noise > 0:
        valid = torch.clamp(valid - torch.rand_like(valid) * label_noise, 0.0, 1.0)
        fake = torch.clamp(fake + torch.rand_like(fake) * label_noise, 0.0, 1.0)
    return valid, fake


def _metrics_header() -> list[str]:
    return ["epoch", "d_loss", "g_loss", "fid", "kid", "num_eval_images"]


def _init_feature_extractor(config: TrainConfig, device: torch.device) -> InceptionFeatureExtractor | None:
    if not config.metrics_enabled:
        return None

    try:
        return InceptionFeatureExtractor(device=device)
    except Exception as first_exc:  # pragma: no cover - environment dependent
        if device.type != "cpu":
            try:
                print("Retrying FID/KID feature extractor on CPU.")
                return InceptionFeatureExtractor(device=torch.device("cpu"))
            except Exception as cpu_exc:
                exc = cpu_exc
        else:
            exc = first_exc
        message = (
            "FID/KID initialization failed (likely missing torchvision Inception weights or network). "
            "Metrics will be skipped. Set strict_metrics=True to fail hard.\n"
            f"Details: {exc}"
        )
        if config.strict_metrics:
            raise RuntimeError(message) from exc
        print(message)
        return None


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
        augment=True,
        hflip_prob=config.hflip_prob,
        color_jitter_strength=config.color_jitter_strength,
    )
    eval_loader, _ = create_imagefolder_dataloader(
        data_root=config.data_root,
        batch_size=min(config.eval_batch_size, config.eval_num_images),
        image_size=config.image_size,
        num_workers=config.num_workers,
        shuffle=True,
        augment=False,
    )

    generator = Generator(latent_dim=config.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    generator.apply(init_weights)
    discriminator.apply(init_weights)

    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=config.g_weight_decay,
    )
    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=config.d_weight_decay,
    )

    feature_extractor = _init_feature_extractor(config, device)
    fixed_noise = torch.randn(config.num_sample_images, config.latent_dim, device=device)
    history_path = output_dir / "history.csv"

    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)} images | classes: {dataset.classes}")
    print(f"Batches per epoch: {len(dataloader)}")

    with history_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_metrics_header())
        writer.writeheader()

        for epoch in range(1, config.epochs + 1):
            d_epoch_loss = 0.0
            g_epoch_loss = 0.0
            metrics = MetricResult(fid=math.nan, kid=math.nan, num_images=0)

            progress = tqdm(dataloader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
            for real_images, _ in progress:
                real_images = real_images.to(device)
                batch_size = real_images.size(0)
                valid, fake = _build_soft_labels(
                    batch_size=batch_size,
                    real_target=config.label_smoothing,
                    fake_target=config.fake_label_value,
                    label_noise=config.label_noise,
                    device=device,
                )

                decay = 1.0 - (epoch - 1) / max(config.epochs - 1, 1)
                noise_std = config.instance_noise_std * max(decay, 0.0)

                optimizer_d.zero_grad(set_to_none=True)
                real_for_d = real_images
                if noise_std > 0:
                    real_for_d = torch.clamp(real_for_d + torch.randn_like(real_for_d) * noise_std, -1.0, 1.0)

                real_logits = discriminator(real_for_d)
                real_loss = criterion(real_logits, valid)

                z = torch.randn(batch_size, config.latent_dim, device=device)
                fake_images = generator(z)
                fake_for_d = fake_images.detach()
                if noise_std > 0:
                    fake_for_d = torch.clamp(fake_for_d + torch.randn_like(fake_for_d) * noise_std, -1.0, 1.0)

                fake_logits = discriminator(fake_for_d)
                fake_loss = criterion(fake_logits, fake)

                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                if config.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), config.grad_clip_norm)
                optimizer_d.step()

                optimizer_g.zero_grad(set_to_none=True)
                z2 = torch.randn(batch_size, config.latent_dim, device=device)
                gen_images = generator(z2)
                gen_for_d = gen_images
                if noise_std > 0:
                    gen_for_d = torch.clamp(gen_for_d + torch.randn_like(gen_for_d) * noise_std, -1.0, 1.0)
                gen_logits = discriminator(gen_for_d)
                g_loss = criterion(gen_logits, valid)
                g_loss.backward()
                if config.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), config.grad_clip_norm)
                optimizer_g.step()

                d_epoch_loss += d_loss.item()
                g_epoch_loss += g_loss.item()
                progress.set_postfix(d_loss=f"{d_loss.item():.4f}", g_loss=f"{g_loss.item():.4f}")

            d_epoch_loss /= len(dataloader)
            g_epoch_loss /= len(dataloader)

            if epoch % config.sample_every == 0 or epoch in {1, config.epochs}:
                generator.eval()
                with torch.no_grad():
                    sample_images = generator(fixed_noise).detach().cpu()
                grid = torchvision.utils.make_grid(sample_images, nrow=4, normalize=True)
                torchvision.utils.save_image(grid, samples_dir / f"epoch_{epoch:04d}.png")
                generator.train()

            if feature_extractor is not None and (epoch % config.eval_every == 0 or epoch in {1, config.epochs}):
                metrics = evaluate_fid_kid(
                    generator=generator,
                    real_loader=eval_loader,
                    feature_extractor=feature_extractor,
                    latent_dim=config.latent_dim,
                    device=device,
                    max_images=config.eval_num_images,
                )

            writer.writerow(
                {
                    "epoch": epoch,
                    "d_loss": f"{d_epoch_loss:.6f}",
                    "g_loss": f"{g_epoch_loss:.6f}",
                    "fid": "" if math.isnan(metrics.fid) else f"{metrics.fid:.6f}",
                    "kid": "" if math.isnan(metrics.kid) else f"{metrics.kid:.6f}",
                    "num_eval_images": metrics.num_images,
                }
            )
            f.flush()

            if epoch % config.checkpoint_every == 0 or epoch == config.epochs:
                ckpt = {
                    "epoch": epoch,
                    "generator_state_dict": generator.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "optimizer_g_state_dict": optimizer_g.state_dict(),
                    "optimizer_d_state_dict": optimizer_d.state_dict(),
                    "config": asdict(config),
                    "metrics": asdict(metrics),
                }
                torch.save(ckpt, checkpoints_dir / f"epoch_{epoch:04d}.pth")

            metrics_txt = (
                f" | FID: {metrics.fid:.2f} | KID: {metrics.kid:.4f}"
                if not math.isnan(metrics.fid) and not math.isnan(metrics.kid)
                else ""
            )
            print(
                f"[{epoch:04d}/{config.epochs}] "
                f"D loss: {d_epoch_loss:.4f} | G loss: {g_epoch_loss:.4f}{metrics_txt}"
            )

    final_generator_path = output_dir / "generator_final.pth"
    final_discriminator_path = output_dir / "discriminator_final.pth"
    torch.save(generator.state_dict(), final_generator_path)
    torch.save(discriminator.state_dict(), final_discriminator_path)

    with (output_dir / "train_config.json").open("w") as f:
        json.dump(asdict(config), f, indent=2)

    print(f"Training done. Saved generator to: {final_generator_path}")
    return final_generator_path
