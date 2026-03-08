# Ablation Report Template

## Goal

Compare GAN training stability and output quality across hyperparameter changes.

## Runs

- baseline: `latent_dim=100, batch_size=16, lr=2e-4`
- latent128: `latent_dim=128, batch_size=16, lr=2e-4`
- batch8: `latent_dim=100, batch_size=8, lr=2e-4`
- lr1e-4: `latent_dim=100, batch_size=16, lr=1e-4`

## Result table

Use `outputs/ablations/summary.md`.

## Interpretation

- Which run had the best FID?
- Which run had the best KID?
- Which run looked visually most stable in sample grids?
- Tradeoff between convergence speed and final quality.
