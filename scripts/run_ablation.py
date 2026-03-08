                      
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-configuration ablation experiments.")
    parser.add_argument("--data-root", default="data/processed_faces", help="ImageFolder dataset root")
    parser.add_argument("--base-output", default="outputs/ablations", help="Directory for all ablation runs")
    parser.add_argument("--epochs", type=int, default=120, help="Epochs per run")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-num-images", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=20)
    return parser.parse_args()


def _read_history(history_path: Path) -> tuple[float, float, float, float]:
    rows = []
    with history_path.open() as f:
        reader = csv.DictReader(f)
        rows.extend(reader)
    if not rows:
        return float("nan"), float("nan"), float("nan"), float("nan")

    last = rows[-1]
    final_d = float(last["d_loss"])
    final_g = float(last["g_loss"])
    valid_fids = [float(r["fid"]) for r in rows if r.get("fid")]
    valid_kids = [float(r["kid"]) for r in rows if r.get("kid")]
    best_fid = min(valid_fids) if valid_fids else float("nan")
    best_kid = min(valid_kids) if valid_kids else float("nan")
    return final_d, final_g, best_fid, best_kid


def _to_markdown(summary_rows: list[dict[str, str]], output_md: Path) -> None:
    lines = [
        "| run | latent_dim | batch_size | lr | final_d_loss | final_g_loss | best_fid | best_kid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {run} | {latent_dim} | {batch_size} | {lr} | {final_d_loss} | {final_g_loss} | {best_fid} | {best_kid} |".format(
                **row
            )
        )
    output_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    from gan_project.train import TrainConfig, train

    args = parse_args()
    base_output = Path(args.base_output)
    base_output.mkdir(parents=True, exist_ok=True)

    experiments = [
        {"run": "baseline", "latent_dim": 100, "batch_size": 16, "lr": 2e-4},
        {"run": "latent128", "latent_dim": 128, "batch_size": 16, "lr": 2e-4},
        {"run": "batch8", "latent_dim": 100, "batch_size": 8, "lr": 2e-4},
        {"run": "lr1e-4", "latent_dim": 100, "batch_size": 16, "lr": 1e-4},
    ]

    summary_rows: list[dict[str, str]] = []

    for exp in experiments:
        run_name = exp["run"]
        run_output = base_output / run_name
        print(f"Running ablation: {run_name}")
        config = TrainConfig(
            data_root=args.data_root,
            output_dir=str(run_output),
            latent_dim=int(exp["latent_dim"]),
            batch_size=int(exp["batch_size"]),
            lr=float(exp["lr"]),
            epochs=args.epochs,
            device=args.device,
            num_workers=args.num_workers,
            eval_num_images=args.eval_num_images,
            eval_every=args.eval_every,
            sample_every=max(10, args.eval_every),
            checkpoint_every=max(40, args.eval_every * 2),
        )
        train(config)

        history_path = run_output / "history.csv"
        final_d, final_g, best_fid, best_kid = _read_history(history_path)
        summary_rows.append(
            {
                "run": run_name,
                "latent_dim": str(exp["latent_dim"]),
                "batch_size": str(exp["batch_size"]),
                "lr": f"{exp['lr']:.1e}",
                "final_d_loss": f"{final_d:.4f}",
                "final_g_loss": f"{final_g:.4f}",
                "best_fid": f"{best_fid:.2f}",
                "best_kid": f"{best_kid:.4f}",
            }
        )

    summary_csv = base_output / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run",
                "latent_dim",
                "batch_size",
                "lr",
                "final_d_loss",
                "final_g_loss",
                "best_fid",
                "best_kid",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_md = base_output / "summary.md"
    _to_markdown(summary_rows, summary_md)
    print(f"Saved: {summary_csv}")
    print(f"Saved: {summary_md}")


if __name__ == "__main__":
    main()
