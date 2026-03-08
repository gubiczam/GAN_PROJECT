from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def to_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]) for col in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def summarize_run(run_dir: Path) -> dict[str, float | int | str] | None:
    history_path = run_dir / "history.csv"
    if not history_path.exists():
        return None

    df = pd.read_csv(history_path)
    if df.empty or "epoch" not in df.columns:
        return None

    for col in ["epoch", "d_loss", "g_loss", "fid", "kid"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("epoch").reset_index(drop=True)
    latest = df.iloc[-1]
    row: dict[str, float | int | str] = {
        "run": run_dir.name,
        "latest_epoch": int(latest.get("epoch", 0)) if not pd.isna(latest.get("epoch")) else 0,
        "final_d_loss": float(latest.get("d_loss")) if not pd.isna(latest.get("d_loss")) else float("nan"),
        "final_g_loss": float(latest.get("g_loss")) if not pd.isna(latest.get("g_loss")) else float("nan"),
    }

    fid_df = df.dropna(subset=["epoch", "fid"]) if "fid" in df.columns else pd.DataFrame()
    kid_df = df.dropna(subset=["epoch", "kid"]) if "kid" in df.columns else pd.DataFrame()

    if not fid_df.empty:
        best_fid_row = fid_df.loc[fid_df["fid"].idxmin()]
        row["best_fid"] = float(best_fid_row["fid"])
        row["best_fid_epoch"] = int(best_fid_row["epoch"])
    else:
        row["best_fid"] = float("nan")
        row["best_fid_epoch"] = -1

    if not kid_df.empty:
        best_kid_row = kid_df.loc[kid_df["kid"].idxmin()]
        row["best_kid"] = float(best_kid_row["kid"])
        row["best_kid_epoch"] = int(best_kid_row["epoch"])
    else:
        row["best_kid"] = float("nan")
        row["best_kid_epoch"] = -1

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize GAN run metrics from outputs/*/history.csv")
    parser.add_argument("--outputs-root", default="outputs", help="Root directory that contains run folders.")
    parser.add_argument("--output-csv", default="outputs/run_summary.csv", help="Output CSV path.")
    parser.add_argument("--output-md", default="outputs/run_summary.md", help="Output Markdown path.")
    parser.add_argument("--top-k", type=int, default=10, help="How many top rows to keep in markdown.")
    args = parser.parse_args()

    outputs_root = Path(args.outputs_root)
    run_dirs = sorted({p.parent for p in outputs_root.glob("**/history.csv")})
    rows = [r for run_dir in run_dirs if (r := summarize_run(run_dir)) is not None]
    if not rows:
        empty_df = pd.DataFrame(
            columns=["run", "latest_epoch", "best_fid", "best_kid", "final_d_loss", "final_g_loss", "best_fid_epoch", "best_kid_epoch"]
        )
        output_csv = Path(args.output_csv)
        output_md = Path(args.output_md)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        empty_df.to_csv(output_csv, index=False)
        with output_md.open("w", encoding="utf-8") as f:
            f.write("# Run Summary\n\nNo runs found.\n")
        print(f"No runs found under: {outputs_root}")
        print(f"Saved empty CSV: {output_csv}")
        print(f"Saved Markdown: {output_md}")
        return

    df = pd.DataFrame(rows)
    if "best_fid" in df.columns:
        df = df.sort_values(["best_fid", "best_kid"], na_position="last")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    top_df = df.head(max(1, int(args.top_k))).copy()
    for col, precision in [("best_fid", 2), ("best_kid", 4), ("final_d_loss", 4), ("final_g_loss", 4)]:
        if col in top_df.columns:
            top_df[col] = top_df[col].map(lambda v: "-" if pd.isna(v) else f"{float(v):.{precision}f}")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    with output_md.open("w", encoding="utf-8") as f:
        f.write("# Run Summary\n\n")
        f.write(to_markdown_table(top_df))
        f.write("\n")

    print(f"Saved CSV: {output_csv}")
    print(f"Saved Markdown: {output_md}")


if __name__ == "__main__":
    main()
