from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import Inception_V3_Weights, inception_v3


def _to_inception_input(images: torch.Tensor) -> torch.Tensor:
    images = (images + 1.0) / 2.0
    images = torch.clamp(images, 0.0, 1.0)
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def _covariance(features: torch.Tensor) -> torch.Tensor:
    features = features - features.mean(dim=0, keepdim=True)
    return (features.T @ features) / max(features.shape[0] - 1, 1)


def _sqrtm_psd(matrix: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    matrix = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    eigenvalues = torch.clamp(eigenvalues, min=0.0)
    return (eigenvectors * torch.sqrt(eigenvalues + eps)) @ eigenvectors.T


def compute_fid(real_features: torch.Tensor, fake_features: torch.Tensor) -> float:
    if real_features.shape[0] < 2 or fake_features.shape[0] < 2:
        return math.nan

    mu_real = real_features.mean(dim=0)
    mu_fake = fake_features.mean(dim=0)
    cov_real = _covariance(real_features)
    cov_fake = _covariance(fake_features)

    cov_real_sqrt = _sqrtm_psd(cov_real)
    cov_prod = cov_real_sqrt @ cov_fake @ cov_real_sqrt
    covmean = _sqrtm_psd(cov_prod)

    diff = mu_real - mu_fake
    fid = diff.dot(diff) + torch.trace(cov_real + cov_fake - 2.0 * covmean)
    return max(float(fid.item()), 0.0)


def _polynomial_kernel(x: torch.Tensor, y: torch.Tensor, degree: int = 3, gamma: float | None = None, coef0: float = 1.0) -> torch.Tensor:
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    return (gamma * (x @ y.T) + coef0) ** degree


def compute_kid(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
    subset_size: int = 100,
    num_subsets: int = 20,
) -> float:
    n_real = real_features.shape[0]
    n_fake = fake_features.shape[0]
    if n_real < 2 or n_fake < 2:
        return math.nan

    subset_size = min(subset_size, n_real, n_fake)
    if subset_size < 2:
        return math.nan

    scores: list[float] = []
    for _ in range(num_subsets):
        real_idx = torch.randperm(n_real, device=real_features.device)[:subset_size]
        fake_idx = torch.randperm(n_fake, device=fake_features.device)[:subset_size]
        x = real_features[real_idx]
        y = fake_features[fake_idx]

        k_xx = _polynomial_kernel(x, x)
        k_yy = _polynomial_kernel(y, y)
        k_xy = _polynomial_kernel(x, y)

        sum_k_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (subset_size * (subset_size - 1))
        sum_k_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (subset_size * (subset_size - 1))
        mean_k_xy = k_xy.mean()
        scores.append(float((sum_k_xx + sum_k_yy - 2.0 * mean_k_xy).item()))
    return float(sum(scores) / len(scores))


class InceptionFeatureExtractor(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=False)
        cast(Any, model).fc = nn.Identity()
        model.eval()
        self.model = model.to(device)
        self.device = device

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = _to_inception_input(images.to(self.device))
        feats = self.model(x)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return feats


@dataclass
class MetricResult:
    fid: float
    kid: float
    num_images: int


@torch.no_grad()
def evaluate_fid_kid(
    generator: nn.Module,
    real_loader: DataLoader,
    feature_extractor: InceptionFeatureExtractor,
    latent_dim: int,
    device: torch.device,
    max_images: int = 256,
) -> MetricResult:
    was_training = generator.training
    generator.eval()

    real_features = []
    fake_features = []
    seen = 0

    for real_images, _ in real_loader:
        if seen >= max_images:
            break
        real_images = real_images.to(device)
        batch_size = real_images.shape[0]
        remaining = max_images - seen
        if batch_size > remaining:
            real_images = real_images[:remaining]
            batch_size = remaining

        z = torch.randn(batch_size, latent_dim, device=device)
        fake_images = generator(z)

        real_features.append(feature_extractor(real_images).cpu())
        fake_features.append(feature_extractor(fake_images).cpu())
        seen += batch_size

    if was_training:
        generator.train()

    if not real_features or not fake_features:
        return MetricResult(fid=math.nan, kid=math.nan, num_images=0)

    real_features_t = torch.cat(real_features, dim=0)
    fake_features_t = torch.cat(fake_features, dim=0)
    fid = compute_fid(real_features_t, fake_features_t)
    kid = compute_kid(real_features_t, fake_features_t)
    return MetricResult(fid=fid, kid=kid, num_images=real_features_t.shape[0])
