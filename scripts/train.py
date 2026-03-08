                      
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 64x64 face DCGAN.")
    parser.add_argument("--data-root", default="data/processed_faces", help="Path to ImageFolder dataset root.")
    parser.add_argument("--output-dir", default="outputs/face_dcgan", help="Directory for logs/models/samples.")
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent vector size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--sample-every", type=int, default=25, help="Save sample grid every N epochs.")
    parser.add_argument("--checkpoint-every", type=int, default=100, help="Save checkpoint every N epochs.")
    parser.add_argument("--eval-every", type=int, default=25, help="Compute FID/KID every N epochs.")
    parser.add_argument("--eval-num-images", type=int, default=256, help="Number of real/fake images for metrics.")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Evaluation batch size for FID/KID.")
    parser.add_argument("--no-metrics", action="store_true", help="Disable FID/KID computation.")
    parser.add_argument("--strict-metrics", action="store_true", help="Fail if FID/KID cannot initialize.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--label-smoothing", type=float, default=0.9, help="Real label target, e.g. 0.9")
    parser.add_argument("--label-noise", type=float, default=0.0, help="Random label perturbation amount.")
    parser.add_argument("--fake-label-value", type=float, default=0.0, help="Fake label target.")
    parser.add_argument("--d-weight-decay", type=float, default=1e-5, help="Discriminator weight decay.")
    parser.add_argument("--g-weight-decay", type=float, default=1e-6, help="Generator weight decay.")
    parser.add_argument("--grad-clip-norm", type=float, default=0.0, help="Gradient clipping norm (0 disables).")
    parser.add_argument(
        "--instance-noise-std",
        type=float,
        default=0.02,
        help="Initial Gaussian noise std added to D input (decays to 0).",
    )
    parser.add_argument("--hflip-prob", type=float, default=0.5, help="RandomHorizontalFlip probability.")
    parser.add_argument(
        "--color-jitter-strength",
        type=float,
        default=0.05,
        help="ColorJitter strength for train-time augmentation.",
    )
    return parser.parse_args()


def main() -> None:
    from gan_project.train import TrainConfig, train

    args = parse_args()
    config = TrainConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        lr=args.lr,
        sample_every=args.sample_every,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        eval_num_images=args.eval_num_images,
        eval_batch_size=args.eval_batch_size,
        metrics_enabled=not args.no_metrics,
        strict_metrics=args.strict_metrics,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        label_smoothing=args.label_smoothing,
        label_noise=args.label_noise,
        fake_label_value=args.fake_label_value,
        d_weight_decay=args.d_weight_decay,
        g_weight_decay=args.g_weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        instance_noise_std=args.instance_noise_std,
        hflip_prob=args.hflip_prob,
        color_jitter_strength=args.color_jitter_strength,
    )
    train(config)


if __name__ == "__main__":
    main()
