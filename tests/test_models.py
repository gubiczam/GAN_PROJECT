from __future__ import annotations

import torch

from gan_project.models import Discriminator, Generator


def test_generator_output_shape() -> None:
    latent_dim = 100
    model = Generator(latent_dim=latent_dim)
    z = torch.randn(8, latent_dim)
    out = model(z)
    assert out.shape == (8, 3, 64, 64)


def test_discriminator_output_shape() -> None:
    model = Discriminator()
    x = torch.randn(8, 3, 64, 64)
    out = model(x)
    assert out.shape == (8, 1)
