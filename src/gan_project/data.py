from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_train_transform(
    image_size: int = 64,
    hflip_prob: float = 0.5,
    color_jitter_strength: float = 0.05,
) -> transforms.Compose:
    transform_steps = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(p=hflip_prob),
    ]
    if color_jitter_strength > 0:
        transform_steps.append(
            transforms.ColorJitter(
                brightness=color_jitter_strength,
                contrast=color_jitter_strength,
                saturation=color_jitter_strength,
                hue=min(0.02, color_jitter_strength / 2),
            )
        )
    transform_steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(transform_steps)


def build_eval_transform(image_size: int = 64) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def create_imagefolder_dataloader(
    data_root: str | Path,
    batch_size: int = 16,
    image_size: int = 64,
    num_workers: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
    augment: bool = True,
    hflip_prob: float = 0.5,
    color_jitter_strength: float = 0.05,
) -> tuple[DataLoader, datasets.ImageFolder]:
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    transform = (
        build_train_transform(
            image_size=image_size,
            hflip_prob=hflip_prob,
            color_jitter_strength=color_jitter_strength,
        )
        if augment
        else build_eval_transform(image_size=image_size)
    )
    dataset = datasets.ImageFolder(root=str(data_root), transform=transform)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )
    return dataloader, dataset
