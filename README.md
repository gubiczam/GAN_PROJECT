# Face DCGAN - Personal GAN Image Generator

Portfolio-grade PyTorch project: train a custom DCGAN on your own face dataset, track objective quality metrics (FID/KID), run ablations, and export visual artifacts.

## 30-sec project pitch

- Problem: generate realistic face-like images from a small personal dataset.
- Method: DCGAN with stabilization tricks and objective quality metrics.
- Proof: reproducible runs, tracked FID/KID, ablation summary, interactive Streamlit demo.

## What is improved

- Objective quality tracking: **FID + KID** logged to `history.csv` every `N` epochs.
- More stable training:
  - `BCEWithLogitsLoss`
  - discriminator without final sigmoid
  - label smoothing (`real=0.9` by default)
  - mild regularization (weight decay + optional instance noise + optional grad clipping)
- Stronger data preprocessing:
  - optional face alignment (MTCNN)
  - consistent square crop + resize
  - controlled augmentation (flip + light color jitter)
- Automated experimentation:
  - 4-run ablation script (latent/batch/lr variants)
  - automatic summary table (`summary.csv` + `summary.md`)
- Better analysis outputs:
  - loss + metric plot from `history.csv`
  - fixed-noise epoch samples
  - latent interpolation GIF

## Project structure

```text
.
|-- assets/
|-- configs/
|-- docs/
|-- scripts/
|   |-- prepare_faces.py
|   |-- train.py
|   |-- generate.py
|   |-- make_gif.py
|   |-- plot_history.py
|   |-- latent_walk.py
|   |-- summarize_runs.py
|   `-- run_ablation.py
|-- webapp/
|   `-- streamlit_app.py
|-- src/gan_project/
|   |-- data.py
|   |-- preprocess.py
|   |-- models.py
|   |-- metrics.py
|   |-- train.py
|   |-- generate.py
|   |-- make_gif.py
|   `-- viz.py
|-- tests/
`-- Generative_Adversarial_Network.ipynb
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional for face alignment:

```bash
pip install -r requirements-extra.txt
```

## 1) Prepare dataset (alignment + crop + optional augmentation)

Input format (`ImageFolder`):

```text
dani_pics/
`-- dani/
    |-- IMG_0001.jpeg
    `-- ...
```

Prepare processed dataset:

```bash
python3 scripts/prepare_faces.py \
  --input-root dani_pics \
  --output-root data/processed_faces \
  --augment-copies 1
```

If `facenet-pytorch` is missing, script falls back to center-crop preprocessing.

## 2) Train with metrics

```bash
python3 scripts/train.py \
  --data-root data/processed_faces \
  --output-dir outputs/face_dcgan \
  --epochs 300 \
  --batch-size 16 \
  --eval-every 25 \
  --eval-num-images 256 \
  --label-smoothing 0.9
```

Key outputs:

- `outputs/face_dcgan/history.csv` (epoch, losses, FID, KID)
- `outputs/face_dcgan/samples/epoch_XXXX.png`
- `outputs/face_dcgan/checkpoints/epoch_XXXX.pth`
- `outputs/face_dcgan/generator_final.pth`

## 3) Generate artifacts

Image grid:

```bash
python3 scripts/generate.py \
  --weights outputs/face_dcgan/generator_final.pth \
  --output outputs/face_dcgan/generated_grid.png \
  --num-images 16
```

Training GIF:

```bash
python3 scripts/make_gif.py \
  --samples-dir outputs/face_dcgan/samples \
  --output outputs/face_dcgan/training_evolution.gif
```

Loss + metric plot:

```bash
python3 scripts/plot_history.py \
  --history outputs/face_dcgan/history.csv \
  --output outputs/face_dcgan/history_plot.png
```

Latent interpolation GIF:

```bash
python3 scripts/latent_walk.py \
  --weights outputs/face_dcgan/generator_final.pth \
  --output outputs/face_dcgan/latent_walk.gif
```

## 4) Run ablations (4 experiments)

```bash
python3 scripts/run_ablation.py \
  --data-root data/processed_faces \
  --base-output outputs/ablations \
  --epochs 120
```

This produces:

- `outputs/ablations/summary.csv`
- `outputs/ablations/summary.md`

## 5) Build objective run leaderboard (for README/CV)

```bash
python3 scripts/summarize_runs.py \
  --outputs-root outputs \
  --output-csv outputs/run_summary.csv \
  --output-md outputs/run_summary.md \
  --top-k 10
```

This produces:

- `outputs/run_summary.csv`
- `outputs/run_summary.md`

## Makefile shortcuts

```bash
make prepare
make train
make generate
make gif
make plot
make latent-walk
make ablation
make summary
make demo
make test
```

## Interactive web demo

Launch local showcase UI:

```bash
streamlit run webapp/streamlit_app.py
```

or:

```bash
make demo
```

What you can click through:

- GAN Intro (short tutorial: concept, architecture, training loop)
- Generating (user mode: source selection, quality controls, cinematic generation flow)
- Developer mode (full diagnostics, analytics, commands, ablations)
- executive overview (KPI cards + pipeline narrative)
- story mode (presentation-ready guided walkthrough)
- run analytics (single-run diagnostics + multi-run comparison)
- data lab (class balance + visual quality checks)
- generated gallery (epoch progression + artifacts)
- generator studio (interactive inference + latent walk creation)
- ablation arena (quantitative experiment ranking)
- command center (copy-ready reproducible CLI flows)

Visual upgrade highlights:

- cinematic mode toggle (animated premium presentation layer)
- metrics cockpit gauges
- architecture diagram panel
- radar + heatmap comparisons for run quality
- before/after raw vs processed visual comparison
- top-run objective leaderboard (FID/KID)

## Reproducibility

- Fix seed when training/generating (default: `42`).
- Keep full command history via `scripts/` and `Makefile`.
- Save every run under `outputs/<run_name>/` with `history.csv` and config.
- Use `scripts/summarize_runs.py` to create a comparable run table.

## Limitations

- Model quality is dataset-size sensitive; very small datasets can overfit.
- FID/KID can be noisy for low image counts; compare runs with the same eval setup.
- Mini training in web UI is educational and short, not a replacement for full training.

## Notes

- Large datasets/checkpoints are ignored by `.gitignore`.
- First FID/KID run may need to download Inception weights via `torchvision`.
- Hungarian checklist: `docs/PORTFOLIO_CHECKLIST_HU.md`
