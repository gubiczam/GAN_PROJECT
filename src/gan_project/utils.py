from __future__ import annotations

import random

import numpy as np
import torch


def select_device(prefer: str = "auto") -> torch.device:
    if prefer not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("prefer must be one of: auto, cpu, cuda, mps")

    if prefer == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if prefer == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    if prefer == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available.")
    return torch.device(prefer)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
