# Face DCGAN - Personal GAN Image Generator

Portfolio-grade deep learning project: a custom DCGAN that learns from my own face dataset and generates new 64x64 portrait images.

## Why this project matters

- End-to-end implementation: data pipeline, model architecture, training loop, checkpoints, sample generation, GIF timeline.
- Real dataset handling: trained on a custom `ImageFolder` dataset (`dani_pics`).
- Reproducible workflow: CLI scripts, fixed seeds, structured outputs, training history logging.
- Clear engineering structure: notebook experiment kept, production code moved into `src/`.

## Showcase

- Training evolution GIF: `assets/dani_evolution.gif`
- Generated samples: `assets/final_generated_grid.png`

## Project structure

```text
.
|-- assets/                     # Portfolio visuals used in README
|-- configs/                    # Example training configuration
|-- scripts/
|   |-- train.py                # Train GAN
|   |-- generate.py             # Generate image grid from trained weights
|   `-- make_gif.py             # Build GIF from saved epoch samples
|-- src/gan_project/
|   |-- data.py                 # ImageFolder dataloader and transforms
|   |-- models.py               # Generator / Discriminator
|   |-- train.py                # Training pipeline
|   |-- generate.py             # Inference utilities
|   `-- make_gif.py             # GIF builder utility
|-- tests/
|   `-- test_models.py          # Shape sanity tests
|-- Generative_Adversarial_Network.ipynb  # Original experiment notebook
|-- requirements.txt
`-- .gitignore
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset format

This project expects `torchvision.datasets.ImageFolder` style folders:

```text
dani_pics/
`-- dani/
    |-- IMG_0001.jpeg
    |-- IMG_0002.jpeg
    `-- ...
```

## Train

```bash
python3 scripts/train.py \
  --data-root dani_pics \
  --output-dir outputs/face_dcgan \
  --epochs 300 \
  --batch-size 16
```

or:

```bash
make train
```

Outputs:

- `outputs/face_dcgan/generator_final.pth`
- `outputs/face_dcgan/discriminator_final.pth`
- `outputs/face_dcgan/history.csv`
- `outputs/face_dcgan/samples/epoch_XXXX.png`
- `outputs/face_dcgan/checkpoints/epoch_XXXX.pth`

## Generate images from trained model

```bash
python3 scripts/generate.py \
  --weights outputs/face_dcgan/generator_final.pth \
  --output outputs/face_dcgan/generated_grid.png \
  --num-images 16
```

## Build training GIF

```bash
python3 scripts/make_gif.py \
  --samples-dir outputs/face_dcgan/samples \
  --output outputs/face_dcgan/training_evolution.gif \
  --fps 2
```

## Model summary

- **Generator**: latent vector -> linear projection -> progressive transposed convolutions -> `tanh` RGB image.
- **Discriminator**: strided convolutions -> binary real/fake score.
- **Loss**: Binary cross-entropy adversarial objective.
- **Optimizer**: Adam (`lr=0.0002`, `betas=(0.5, 0.999)`).

## CV-ready talking points

- Designed and trained a complete GAN image generator from scratch using PyTorch.
- Built a reproducible deep learning pipeline from raw personal images to generated outputs.
- Productionized notebook research into modular, testable Python code suitable for collaboration.
- Implemented checkpointing, qualitative monitoring, and export tools for model analysis.

## Notes

- Large datasets, checkpoints, and generated artifacts are excluded in `.gitignore`.
- Original notebook workflow is preserved for transparency and school presentation context.
- Hungarian portfolio checklist: `docs/PORTFOLIO_CHECKLIST_HU.md`
