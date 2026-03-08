from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transform(image_size: int = 64) -> transforms.Compose:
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
) -> tuple[DataLoader, datasets.ImageFolder]:
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    dataset = datasets.ImageFolder(root=str(data_root), transform=build_transform(image_size))
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )
    return dataloader, dataset
