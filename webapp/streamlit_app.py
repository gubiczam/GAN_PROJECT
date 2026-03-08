from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
CORE_COLUMNS = ["epoch", "d_loss", "g_loss", "fid", "kid", "num_eval_images"]
PLOT_TEMPLATE = "plotly_white"
COLOR_PRIMARY = "#bb3e28"
COLOR_SECONDARY = "#16425b"
COLOR_TERTIARY = "#3a7d44"
COLOR_WARN = "#da8a00"
DOWNLOADABLE_DATASETS = [
    {
        "key": "mnist",
        "label": "MNIST Digits",
        "kind": "digits",
        "description": "Kézzel írt számjegyek (0-9).",
    },
    {
        "key": "cifar10",
        "label": "CIFAR-10 Images",
        "kind": "objects",
        "description": "Általános képek 10 osztályban (autó, madár, stb.).",
    },
    {
        "key": "lfw_people",
        "label": "LFW Faces",
        "kind": "faces",
        "description": "Közismert emberek arcképei (LFW).",
    },
]


def load_css() -> None:
    css_path = PROJECT_ROOT / "webapp/style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


@st.cache_data
def find_images(root: str) -> list[str]:
    root_path = Path(root)
    if not root_path.exists():
        return []
    files = [p for p in root_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return [str(p) for p in sorted(files)]


@st.cache_data
def class_distribution(root: str) -> pd.DataFrame:
    root_path = Path(root)
    rows = []
    if not root_path.exists():
        return pd.DataFrame(columns=["class_name", "count"])

    for class_dir in sorted(root_path.iterdir()):
        if class_dir.is_dir():
            rows.append({"class_name": class_dir.name, "count": len(find_images(str(class_dir)))})
    return pd.DataFrame(rows)


@st.cache_data
def discover_run_dirs(outputs_root: str) -> list[str]:
    root = Path(outputs_root)
    if not root.exists():
        return []
    history_files = sorted(root.glob("**/history.csv"))
    return [str(path.parent) for path in history_files]


def sanitize_history(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in CORE_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    for col in ["epoch", "d_loss", "g_loss", "fid", "kid", "num_eval_images"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.sort_values("epoch").reset_index(drop=True)
    return out


@st.cache_data
def load_history(history_path: str) -> pd.DataFrame:
    path = Path(history_path)
    if not path.exists():
        return pd.DataFrame(columns=CORE_COLUMNS)
    return sanitize_history(pd.read_csv(path))


@st.cache_data
def load_train_config(path: str) -> dict:
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text())
    except Exception:
        return {}


def stat_card(label: str, value: str, subtitle: str = "", tone: str = "neutral") -> None:
    tone_class = f"card-{tone}"
    st.markdown(
        f"""
        <div class="stat-card {tone_class}">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def fmt_float(v: float | int | None, digits: int = 4) -> str:
    if v is None or pd.isna(v):
        return "-"
    return f"{float(v):.{digits}f}"


def latest_epoch(df: pd.DataFrame) -> int | None:
    if df.empty or df["epoch"].dropna().empty:
        return None
    return int(df["epoch"].dropna().max())


def best_metric_epoch(df: pd.DataFrame, metric: str) -> tuple[float | None, int | None]:
    valid = df.dropna(subset=[metric, "epoch"])
    if valid.empty:
        return None, None
    idx = valid[metric].idxmin()
    row = valid.loc[idx]
    return float(row[metric]), int(row["epoch"])


def trend_slope(df: pd.DataFrame, col: str, tail_points: int = 6) -> float | None:
    valid = df.dropna(subset=["epoch", col])
    if len(valid) < 3:
        return None
    tail = valid.tail(tail_points)
    if len(tail) < 3:
        return None
    x = tail["epoch"].to_numpy()
    y = tail[col].to_numpy()
    slope = np.polyfit(x, y, deg=1)[0]
    return float(slope)


def run_health_label(fid: float | None) -> tuple[str, str]:
    if fid is None:
        return "No metric", "warn"
    if fid < 80:
        return "Excellent", "good"
    if fid < 130:
        return "Good", "neutral"
    if fid < 200:
        return "Developing", "warn"
    return "Early stage", "bad"


def figure_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template=PLOT_TEMPLATE,
        title=title,
        title_font=dict(size=20),
        legend_title_text="",
        height=430,
        margin=dict(l=18, r=18, t=60, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.75)",
    )
    return fig


def gauge_figure(
    value: float | None,
    title: str,
    min_val: float,
    max_val: float,
    better_low: bool = True,
    accent: str = COLOR_PRIMARY,
) -> go.Figure:
    v = float(value) if value is not None and not pd.isna(value) else min_val
    threshold = min_val + 0.35 * (max_val - min_val) if better_low else min_val + 0.65 * (max_val - min_val)
    bar_color = accent
    if better_low and v <= threshold:
        bar_color = COLOR_TERTIARY
    if (not better_low) and v >= threshold:
        bar_color = COLOR_TERTIARY

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=v,
            number={"font": {"size": 28}},
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [min_val, max_val]},
                "bar": {"color": bar_color},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#e9d7c3",
                "steps": [
                    {"range": [min_val, min_val + (max_val - min_val) * 0.5], "color": "#f4fbf6"},
                    {"range": [min_val + (max_val - min_val) * 0.5, max_val], "color": "#fff6ef"},
                ],
            },
        )
    )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        margin=dict(l=8, r=8, t=45, b=8),
        height=255,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def architecture_graph() -> None:
    dot = """
digraph G {
    graph [pad="0.3", ranksep="0.6", nodesep="0.5"];
    node [shape=box, style="rounded,filled", color="#c7a17a", fillcolor="#fff4e6", fontname="Helvetica"];
    edge [color="#9a5f43", penwidth=1.3];

    subgraph cluster_gen {
        label="Generator";
        color="#f1caa4";
        z[label="z (latent vector)"];
        l1[label="Linear + Reshape"];
        ct1[label="ConvTranspose Block x4"];
        out[label="64x64x3 image (tanh)"];
        z -> l1 -> ct1 -> out;
    }

    subgraph cluster_disc {
        label="Discriminator";
        color="#b8d2e6";
        img[label="64x64x3 image"];
        c1[label="Conv Block x4"];
        logit[label="Real/Fake logit"];
        img -> c1 -> logit;
    }
}
"""
    try:
        st.graphviz_chart(dot, width="stretch")
    except Exception:
        st.info("Architecture graph rendering unavailable in this environment.")


def run_summary_dataframe(run_options: list[str]) -> pd.DataFrame:
    rows = []
    for run_path in run_options:
        path = Path(run_path)
        hist = load_history(str(path / "history.csv"))
        if hist.empty:
            continue
        latest = hist.iloc[-1]
        bf, bf_epoch = best_metric_epoch(hist, "fid")
        bk, bk_epoch = best_metric_epoch(hist, "kid")
        rows.append(
            {
                "run": path.name,
                "latest_epoch": latest.get("epoch"),
                "final_d_loss": latest.get("d_loss"),
                "final_g_loss": latest.get("g_loss"),
                "best_fid": bf,
                "best_fid_epoch": bf_epoch,
                "best_kid": bk,
                "best_kid_epoch": bk_epoch,
            }
        )
    return pd.DataFrame(rows)


def discover_preset_models() -> list[dict[str, Path | str]]:
    candidates = [
        {
            "label": "Dani Faces (stabil modell)",
            "weights": PROJECT_ROOT / "outputs/face_dcgan/generator_final.pth",
            "dataset": PROJECT_ROOT / "data/processed_faces",
        },
        {
            "label": "Legacy Face Model",
            "weights": PROJECT_ROOT / "generator_final.pth",
            "dataset": PROJECT_ROOT / "dani_pics",
        },
    ]
    presets: list[dict[str, Path | str]] = []
    for item in candidates:
        weights = item["weights"]
        if isinstance(weights, Path) and weights.exists():
            presets.append(item)
    return presets


def save_uploaded_images(uploaded_files: list[object], target_root: Path) -> Path:
    dataset_root = target_root / "raw_dataset"
    class_dir = dataset_root / "user"
    class_dir.mkdir(parents=True, exist_ok=True)
    for idx, file in enumerate(uploaded_files):
        file_name = Path(getattr(file, "name", f"{idx:05d}.jpg")).name
        suffix = Path(file_name).suffix.lower() or ".jpg"
        out_name = f"{idx:05d}{suffix}"
        out_path = class_dir / out_name
        out_path.write_bytes(file.getbuffer())  # type: ignore[union-attr]
    find_images.clear()
    class_distribution.clear()
    return dataset_root


def upscale_image(image_path: Path, target_min_side: int) -> None:
    image = Image.open(image_path).convert("RGB")
    min_side = min(image.size)
    if min_side >= target_min_side:
        return
    scale = target_min_side / min_side
    new_size = (int(image.width * scale), int(image.height * scale))
    image = image.resize(new_size, Image.Resampling.LANCZOS)
    image.save(image_path, quality=95)


def animate_reveal(image_path: Path, caption: str) -> None:
    final = np.asarray(Image.open(image_path).convert("RGB"))
    noise = np.random.randint(0, 255, size=final.shape, dtype=np.uint8)
    placeholder = st.empty()
    for alpha in np.linspace(0, 1, 14):
        frame = ((1.0 - alpha) * noise + alpha * final).astype(np.uint8)
        placeholder.image(frame, caption=caption, width="stretch")
        time.sleep(0.035)


def sanitize_class_name(name: str) -> str:
    lowered = "".join(ch.lower() if ch.isalnum() else "_" for ch in name)
    cleaned = "_".join(part for part in lowered.split("_") if part)
    return cleaned or "class_unknown"


def preview_image_grid(image_paths: list[str], max_items: int = 12, columns: int = 6) -> None:
    preview = image_paths[:max_items]
    if not preview:
        return
    cols = st.columns(columns)
    for idx, image_path in enumerate(preview):
        caption = Path(image_path).parent.name.replace("_", " ")
        cols[idx % columns].image(image_path, caption=caption, width="stretch")


def preview_uploaded_grid(uploaded_files: list[object], max_items: int = 8, columns: int = 4) -> None:
    preview = uploaded_files[:max_items]
    if not preview:
        return
    cols = st.columns(columns)
    for idx, file in enumerate(preview):
        name = Path(getattr(file, "name", f"image_{idx+1}.jpg")).name
        cols[idx % columns].image(file.getvalue(), caption=name, width="stretch")  # type: ignore[union-attr]


def dataset_card(dataset_info: dict[str, str]) -> None:
    st.markdown(
        f"""
        <div class="stat-card card-neutral">
            <div class="stat-label">{dataset_info["label"]}</div>
            <div class="stat-subtitle">{dataset_info["description"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def download_public_dataset(
    dataset_key: str,
    target_root: Path,
    max_images: int = 2000,
) -> tuple[Path, dict[str, int]]:
    import torchvision.datasets as datasets

    export_root = target_root / dataset_key
    raw_root = export_root / "raw_dataset"
    existing = find_images(str(raw_root))
    if existing:
        class_count = len([d for d in raw_root.iterdir() if d.is_dir()])
        return raw_root, {"images": len(existing), "classes": class_count}

    download_root = export_root / "torchvision_cache"
    download_root.mkdir(parents=True, exist_ok=True)

    if dataset_key == "mnist":
        dataset = datasets.MNIST(root=str(download_root), train=True, download=True)
    elif dataset_key == "cifar10":
        dataset = datasets.CIFAR10(root=str(download_root), train=True, download=True)
    elif dataset_key == "lfw_people":
        dataset = datasets.LFWPeople(root=str(download_root), split="train", download=True)
    else:
        raise ValueError(f"Unsupported dataset key: {dataset_key}")

    classes = list(getattr(dataset, "classes", []))
    raw_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    total = len(dataset)
    sample_count = min(max_images, total)
    indices = rng.choice(total, size=sample_count, replace=False).tolist()
    class_counts: dict[str, int] = {}

    for sample_idx in indices:
        image, target = dataset[int(sample_idx)]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")

        target_value = target
        if isinstance(target, (list, tuple, np.ndarray)):
            target_value = int(np.asarray(target).reshape(-1)[0])
        if isinstance(target_value, (int, np.integer)):
            class_idx = int(target_value)
            class_name = classes[class_idx] if 0 <= class_idx < len(classes) else f"class_{class_idx:03d}"
        else:
            class_name = str(target_value)

        safe_class = sanitize_class_name(class_name)
        class_dir = raw_root / safe_class
        class_dir.mkdir(parents=True, exist_ok=True)
        item_id = class_counts.get(safe_class, 0)
        class_counts[safe_class] = item_id + 1
        image.save(class_dir / f"{item_id:05d}.jpg", quality=95)

    find_images.clear()
    class_distribution.clear()
    return raw_root, {"images": sample_count, "classes": len(class_counts)}


def show_generation_stepper(current_step: int) -> None:
    labels = ["1. Source", "2. Settings", "3. Generate"]
    blocks = []
    for idx, label in enumerate(labels, start=1):
        state = "current" if idx == current_step else ("done" if idx < current_step else "todo")
        blocks.append(f'<div class="step-chip {state}">{label}</div>')
    st.markdown('<div class="stepper-wrap">' + "".join(blocks) + "</div>", unsafe_allow_html=True)


def before_after_showcase(raw_root: Path, processed_root: Path) -> None:
    raw = find_images(str(raw_root))
    proc = find_images(str(processed_root))
    if not raw or not proc:
        return

    st.markdown("### Raw vs processed showcase")
    idx = st.slider("Minta index", min_value=0, max_value=max(0, min(len(raw), len(proc)) - 1), value=0, step=1)
    blend_pct = st.slider("Összehasonlítás (Raw -> Processed)", min_value=0, max_value=100, value=50, step=5)
    alpha = blend_pct / 100.0

    raw_img = Image.open(raw[idx]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    proc_img = Image.open(proc[idx]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    blended = Image.blend(raw_img, proc_img, alpha=alpha)

    st.image(blended, caption=f"Blend: {blend_pct}% processed", width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.image(raw_img, caption="Raw", width="stretch")
    with c2:
        st.image(proc_img, caption="Processed", width="stretch")


def show_top_runs_scoreboard(limit: int = 5) -> None:
    run_options = discover_run_dirs(str(PROJECT_ROOT / "outputs"))
    summary = run_summary_dataframe(run_options)
    if summary.empty:
        return

    ranked = summary.dropna(subset=["best_fid", "best_kid"]).sort_values(["best_fid", "best_kid"]).head(limit).copy()
    if ranked.empty:
        return

    ranked["best_fid"] = ranked["best_fid"].map(lambda v: f"{float(v):.2f}")
    ranked["best_kid"] = ranked["best_kid"].map(lambda v: f"{float(v):.4f}")
    ranked["final_d_loss"] = ranked["final_d_loss"].map(lambda v: "-" if pd.isna(v) else f"{float(v):.4f}")
    ranked["final_g_loss"] = ranked["final_g_loss"].map(lambda v: "-" if pd.isna(v) else f"{float(v):.4f}")
    ranked["latest_epoch"] = ranked["latest_epoch"].fillna(0).astype(int)

    st.markdown("### Leaderboard (hiteles objektív metrikával)")
    st.dataframe(
        ranked[
            ["run", "latest_epoch", "best_fid", "best_kid", "final_d_loss", "final_g_loss", "best_fid_epoch", "best_kid_epoch"]
        ],
        width="stretch",
        hide_index=True,
    )


def training_timeline(
    source_mode: str,
    run_mode: str,
    uploaded_files: list[object],
    dataset_for_training: Path | None,
    align_faces: bool,
    dataset_kind: str,
    mini_epochs: int,
    mini_batch_size: int,
    device: str,
    run_id: str,
    source_note: str,
    selected_weights: Path | None,
) -> tuple[Path | None, str, object]:
    timeline = st.status("Pipeline started", expanded=True)
    timeline.write("1/4 Input validation")

    # Optional mini-train flow for uploaded images.
    if source_mode == "Upload images" and run_mode == "Mini training on uploaded images":
        if len(uploaded_files) < 8:
            raise RuntimeError("Mini tanításhoz legalább 8 feltöltött képre van szükség.")
        timeline.write("2/4 Preprocess uploaded images")
        from gan_project.preprocess import prepare_faces_dataset
        from gan_project.train import TrainConfig, train

        upload_root = PROJECT_ROOT / "outputs" / "user_uploads" / run_id
        dataset_for_training = save_uploaded_images(uploaded_files, upload_root)
        processed_root = upload_root / "processed"
        prepare_faces_dataset(
            input_root=str(dataset_for_training),
            output_root=str(processed_root),
            image_size=64,
            align_faces=align_faces,
            augment_copies=1,
        )
        timeline.write("3/4 Mini training")
        user_run = PROJECT_ROOT / "outputs" / "user_runs" / f"upload_{run_id}"
        selected_weights = train(
            TrainConfig(
                data_root=str(processed_root),
                output_dir=str(user_run),
                epochs=int(mini_epochs),
                batch_size=int(mini_batch_size),
                metrics_enabled=False,
                strict_metrics=False,
                sample_every=max(4, int(mini_epochs) // 4),
                checkpoint_every=int(mini_epochs),
                device=device,
            )
        )
        source_note = f"{source_note} | run: {user_run.name}"

    if source_mode == "Download dataset" and run_mode == "Mini training on this dataset":
        if dataset_for_training is None or not dataset_for_training.exists():
            raise RuntimeError("Mini tanításhoz előbb tölts le egy datasetet.")
        timeline.write("2/4 Preprocess downloaded dataset")
        from gan_project.preprocess import prepare_faces_dataset
        from gan_project.train import TrainConfig, train

        source_root = PROJECT_ROOT / "outputs" / "user_download_runs" / run_id
        processed_root = source_root / "processed"
        prepare_faces_dataset(
            input_root=str(dataset_for_training),
            output_root=str(processed_root),
            image_size=64,
            align_faces=align_faces,
            augment_copies=0 if dataset_kind == "digits" else 1,
        )
        timeline.write("3/4 Mini training")
        user_run = PROJECT_ROOT / "outputs" / "user_runs" / f"download_{run_id}"
        selected_weights = train(
            TrainConfig(
                data_root=str(processed_root),
                output_dir=str(user_run),
                epochs=int(mini_epochs),
                batch_size=int(mini_batch_size),
                metrics_enabled=False,
                strict_metrics=False,
                sample_every=max(4, int(mini_epochs) // 4),
                checkpoint_every=int(mini_epochs),
                device=device,
            )
        )
        source_note = f"{source_note} | run: {user_run.name}"

    timeline.update(label="Pipeline ready for generation", state="running", expanded=True)
    return selected_weights, source_note, timeline


def show_user_experience(default_run: Path) -> None:
    page_header(
        "Generating",
        "Válassz adatforrást, állítsd be a minőséget, majd nézd végig látványosan, ahogy elkészül a képgenerálás.",
    )

    presets = discover_preset_models()
    fallback_weights = default_run / "generator_final.pth"
    if fallback_weights.exists() and not any(Path(item["weights"]) == fallback_weights for item in presets):
        presets.append(
            {
                "label": f"Active run ({default_run.name})",
                "weights": fallback_weights,
                "dataset": PROJECT_ROOT / "data/processed_faces",
            }
        )
    if not presets:
        st.error("Nem találtam előre betanított modellt. Előbb futtasd a tréninget.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        stat_card("Forrás", "3 opció", "Preset / Letöltés / Feltöltés", tone="neutral")
    with c2:
        stat_card("Generálás", "1 kattintás", "Animált reveal + download", tone="good")
    with c3:
        stat_card("Mini tréning", "opcionális", "Saját vagy letöltött adaton", tone="neutral")

    with st.expander("Portfolio proof panel", expanded=False):
        left, right = st.columns([1.35, 1.0])
        with left:
            before_after_showcase(PROJECT_ROOT / "dani_pics", PROJECT_ROOT / "data/processed_faces")
        with right:
            show_top_runs_scoreboard(limit=5)

    show_generation_stepper(1)
    st.markdown("### 1) Adatforrás kiválasztása")
    source_mode = st.radio(
        "Miből dolgozzon a rendszer?",
        ["Preset model", "Download dataset", "Upload images"],
        horizontal=True,
    )

    selected_weights: Path | None = None
    dataset_for_training: Path | None = None
    dataset_kind = "faces"
    source_note = ""
    uploaded_files: list[object] = []
    run_mode: str = "Instant generation"
    mini_epochs = 16
    mini_batch_size = 12
    align_faces = False
    downloaded_dataset: Path | None = None

    if source_mode == "Preset model":
        preset_labels = [str(item["label"]) for item in presets]
        chosen_label = st.selectbox("Preset profil", preset_labels)
        chosen = next(item for item in presets if item["label"] == chosen_label)
        selected_weights = Path(chosen["weights"])
        dataset_dir = Path(chosen["dataset"])
        source_note = f"Preset: {chosen_label} | modell: {selected_weights.name}"
        preview_images = find_images(str(dataset_dir))
        if preview_images:
            st.markdown("Preview")
            preview_image_grid(preview_images, max_items=12, columns=6)
        else:
            st.info("Ehhez a presethez most nincs lokális preview kép.")

    elif source_mode == "Download dataset":
        st.markdown("Válassz internetes datasetet és töltsd le közvetlenül az appból.")
        dataset_labels = [item["label"] for item in DOWNLOADABLE_DATASETS]
        selected_label = st.selectbox("Publikus dataset", dataset_labels, index=2)
        selected_dataset = next(item for item in DOWNLOADABLE_DATASETS if item["label"] == selected_label)
        dataset_card(selected_dataset)
        dataset_kind = selected_dataset["kind"]
        max_download = st.slider("Letöltendő minták száma", min_value=200, max_value=5000, value=1500, step=100)
        state_key = f"downloaded_dataset_{selected_dataset['key']}"
        download_root = PROJECT_ROOT / "data" / "downloaded_datasets"
        cached = download_root / selected_dataset["key"] / "raw_dataset"
        downloaded_dataset = Path(st.session_state.get(state_key, "")) if st.session_state.get(state_key) else None
        if downloaded_dataset is None and cached.exists():
            downloaded_dataset = cached

        if st.button("Dataset letöltése", width="content"):
            with st.spinner("Letöltés és előkészítés..."):
                downloaded_dataset, stats = download_public_dataset(
                    dataset_key=selected_dataset["key"],
                    target_root=download_root,
                    max_images=int(max_download),
                )
            st.session_state[state_key] = str(downloaded_dataset)
            st.success(
                f"Letöltve: {selected_dataset['label']} | képek: {stats['images']} | osztályok: {stats['classes']}"
            )

        if downloaded_dataset and downloaded_dataset.exists():
            download_preview = find_images(str(downloaded_dataset))
            if download_preview:
                d1, d2 = st.columns(2)
                with d1:
                    stat_card("Letöltött képek", str(len(download_preview)), selected_dataset["label"], tone="good")
                with d2:
                    class_count = len([d for d in downloaded_dataset.iterdir() if d.is_dir()])
                    stat_card("Osztályok", str(class_count), "dataset class count", tone="neutral")
                preview_image_grid(download_preview, max_items=12, columns=6)

            run_mode = st.radio(
                "Futtatási mód",
                ["Instant generation", "Mini training on this dataset"],
                horizontal=True,
                key=f"run_mode_{selected_dataset['key']}",
            )
            if run_mode == "Instant generation":
                selected_weights = Path(presets[0]["weights"])
                source_note = f"Download source ({selected_dataset['label']}) + instant model"
            else:
                dataset_for_training = downloaded_dataset
                mini_epochs = st.slider("Mini tréning epoch", min_value=8, max_value=40, value=16, step=2)
                mini_batch_size = st.slider("Batch size", min_value=8, max_value=32, value=12, step=4)
                align_faces = dataset_kind == "faces" and st.toggle("Arcigazítás (face datasetnél ajánlott)", value=False)
                source_note = f"Mini tréning source: {selected_dataset['label']}"
                st.warning("Mini tréning néhány perc lehet a hardvertől függően.")
        else:
            st.info("Először töltsd le a datasetet.")

    else:
        uploaded_files = st.file_uploader(
            "Tölts fel arcképeket (JPG/PNG)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        ) or []
        if uploaded_files:
            preview_uploaded_grid(uploaded_files, max_items=8, columns=4)
            st.caption(f"Feltöltött képek: {len(uploaded_files)}")

        run_mode = st.radio(
            "Futtatási mód",
            ["Instant generation", "Mini training on uploaded images"],
            horizontal=True,
        )
        if run_mode == "Instant generation":
            selected_weights = Path(presets[0]["weights"])
            source_note = "Upload source + instant model"
            st.info("Azonnali generálás előre betanított modellel.")
        else:
            dataset_kind = "faces"
            mini_epochs = st.slider("Mini tréning epoch", min_value=8, max_value=40, value=18, step=2)
            mini_batch_size = st.slider("Batch size", min_value=8, max_value=32, value=12, step=4)
            align_faces = st.toggle("Arcigazítás", value=False)
            source_note = "Mini tréning source: uploaded images"
            st.warning("Mini tanítás néhány perc lehet, géptől függően.")

    if source_mode == "Preset model":
        source_ready = True
    elif source_mode == "Download dataset":
        source_ready = downloaded_dataset is not None and downloaded_dataset.exists()
    elif run_mode == "Mini training on uploaded images":
        source_ready = len(uploaded_files) >= 8
    else:
        source_ready = len(uploaded_files) >= 1

    show_generation_stepper(2 if source_ready else 1)
    st.markdown("### 2) Minőség és beállítások")
    quality = st.select_slider(
        "Kimeneti minőség",
        options=["Gyors (256px)", "Részletes (512px)", "Ultra (768px)"],
        value="Részletes (512px)",
    )
    quality_map = {
        "Gyors (256px)": 256,
        "Részletes (512px)": 512,
        "Ultra (768px)": 768,
    }
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        num_images = st.slider("Variációk száma", min_value=1, max_value=16, value=4, step=1)
    with col_b:
        seed = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
    with col_c:
        device = st.selectbox("Eszköz", ["auto", "cpu", "mps", "cuda"], index=0)

    show_generation_stepper(3 if source_ready else 2)
    st.markdown("### 3) Generálás")
    if not source_ready:
        st.warning("A forrás még nincs kész a generáláshoz. Tölts le/fel mintákat, vagy válassz presetet.")

    if st.button("Generate now", type="primary", width="stretch", disabled=not source_ready):
        try:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = PROJECT_ROOT / "outputs" / "user_experience"
            output_dir.mkdir(parents=True, exist_ok=True)
            final_path = output_dir / f"portrait_{run_id}.png"

            selected_weights, source_note, timeline = training_timeline(
                source_mode=source_mode,
                run_mode=run_mode,
                uploaded_files=uploaded_files,
                dataset_for_training=dataset_for_training,
                align_faces=align_faces,
                dataset_kind=dataset_kind,
                mini_epochs=int(mini_epochs),
                mini_batch_size=int(mini_batch_size),
                device=device,
                run_id=run_id,
                source_note=source_note,
                selected_weights=selected_weights,
            )

            if selected_weights is None:
                selected_weights = Path(presets[0]["weights"])

            from gan_project.generate import generate_grid

            nrow = int(np.ceil(np.sqrt(num_images)))
            timeline.write("4/4 Image generation + upscale")
            generate_grid(
                weights_path=selected_weights,
                output_path=final_path,
                latent_dim=100,
                num_images=int(num_images),
                seed=int(seed),
                nrow=nrow,
                device=device,
            )

            upscale_image(final_path, target_min_side=quality_map[quality])
            timeline.update(label="Pipeline finished", state="complete", expanded=False)
            animate_reveal(final_path, caption="Kész eredmény")

            st.success("Kész! A kép elkészült.")
            st.markdown(
                f"""
                <div class="result-badges">
                  <span class="result-chip">Seed: {int(seed)}</span>
                  <span class="result-chip">Variációk: {int(num_images)}</span>
                  <span class="result-chip">Quality: {quality}</span>
                  <span class="result-chip">Device: {device}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(source_note)
            st.image(str(final_path), width="stretch")
            st.download_button(
                "Letöltés (PNG)",
                data=final_path.read_bytes(),
                file_name=final_path.name,
                mime="image/png",
                width="stretch",
            )
            with st.expander("Generation details", expanded=False):
                st.json(
                    {
                        "output": str(final_path),
                        "source_mode": source_mode,
                        "run_mode": run_mode,
                        "weights": str(selected_weights),
                        "seed": int(seed),
                        "num_images": int(num_images),
                        "device": device,
                        "run_id": run_id,
                    }
                )
        except Exception as exc:
            st.error(f"Hiba történt: {exc}")

def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">Portfolio Showcase</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_gan_intro() -> None:
    page_header(
        "GAN Intro",
        "Rövid, lépésenkénti tutorial: mi a GAN, hogyan tanul, és hogyan épül fel ebben a projektben.",
    )

    step = st.radio(
        "Lépések",
        [
            "1) Alapötlet",
            "2) Felépítés",
            "3) Tanítási ciklus",
            "4) Stabilitási trükkök",
            "5) Projekt térkép",
        ],
        horizontal=True,
    )

    if step.startswith("1"):
        st.markdown("### Mi is az a GAN?")
        st.markdown(
            """
            Egy GAN két hálózat versenye:
            - `Generator (G)`: új képeket készít zajból.
            - `Discriminator (D)`: eldönti, hogy egy kép valódi vagy generált.

            A cél: a Generator egyre jobb hamis képeket készítsen, amik már megtévesztik a Discriminatort.
            """
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            stat_card("Generator", "Képet alkot", "zaj -> kép", tone="good")
        with c2:
            stat_card("Discriminator", "Ellenőriz", "valódi vs hamis", tone="neutral")
        with c3:
            stat_card("Eredmény", "Minőség nő", "iteratív verseny", tone="neutral")

        st.markdown("### Interaktív intuíció")
        g_skill = st.slider("Generator erősség", min_value=0, max_value=100, value=55, step=1)
        d_skill = st.slider("Discriminator erősség", min_value=0, max_value=100, value=60, step=1)
        fool_rate = 1.0 / (1.0 + np.exp(-(g_skill - d_skill) / 10.0))
        progress = int(np.clip(fool_rate * 100, 0, 100))
        st.caption(f"Becsült megtévesztési arány: {progress}%")
        st.progress(progress)

    elif step.startswith("2"):
        st.markdown("### GAN felépítés")
        architecture_graph()
        left, right = st.columns(2)
        with left:
            st.markdown("#### Generator")
            st.code(
                """Input: z ~ N(0,1) [latent vector]
Linear + reshape
ConvTranspose blokkok
Output: 64x64x3 (tanh)""",
                language="text",
            )
        with right:
            st.markdown("#### Discriminator")
            st.code(
                """Input: 64x64x3 kép
Conv blokkok
Logit kimenet (real/fake)
Loss: BCEWithLogitsLoss""",
                language="text",
            )

    elif step.startswith("3"):
        st.markdown("### Tanítás egy epochban")
        st.code(
            """for real_batch in dataloader:
    # 1) Train D on real + fake
    d_loss = BCEWithLogitsLoss(D(real), real_label) + BCEWithLogitsLoss(D(G(z).detach()), fake_label)
    d_loss.backward(); opt_d.step()

    # 2) Train G to fool D
    g_loss = BCEWithLogitsLoss(D(G(z2)), real_label)
    g_loss.backward(); opt_g.step()""",
            language="python",
        )

        flow_df = pd.DataFrame(
            [
                {"Lépés": "A", "Mi történik": "Valódi batch -> D", "Cél": "D ismerje fel a valós képet"},
                {"Lépés": "B", "Mi történik": "Generált batch -> D", "Cél": "D ismerje fel a hamisat"},
                {"Lépés": "C", "Mi történik": "Generált batch -> D (G update)", "Cél": "G megtévessze D-t"},
                {"Lépés": "D", "Mi történik": "Lossok logolása", "Cél": "stabil tanulás követése"},
            ]
        )
        st.dataframe(flow_df, width="stretch")

    elif step.startswith("4"):
        st.markdown("### Stabilitási trükkök a projektben")
        tricks_df = pd.DataFrame(
            [
                {"Technika": "BCEWithLogitsLoss", "Miért jó": "Numerikusan stabilabb, mint a Sigmoid + BCE."},
                {"Technika": "Label smoothing (real=0.9)", "Miért jó": "Kevésbé overconfident D, jobb konvergencia."},
                {"Technika": "Label noise", "Miért jó": "Csökkenti a túl gyors D dominanciát."},
                {"Technika": "Weight decay + grad clipping", "Miért jó": "Mérsékli a szélsőséges kilengéseket."},
                {"Technika": "FID/KID", "Miért jó": "Objektív minőségmérés, nem csak vizuális benyomás."},
            ]
        )
        st.dataframe(tricks_df, width="stretch")
        st.info("Ez a projekt ezeket a stabilitási elemeket használja a tréning loopban.")

    else:
        st.markdown("### Hogy néz ki ez konkrétan ebben a repo-ban?")
        st.markdown(
            """
            - `scripts/prepare_faces.py`: adatelőkészítés (crop/align/augment).
            - `scripts/train.py`: DCGAN tanítás + FID/KID logolás.
            - `scripts/plot_history.py`, `scripts/make_gif.py`: vizualizáció.
            - `webapp/streamlit_app.py`: bemutató UI (intro + generating + developer mode).
            """
        )
        st.code(
            """# 1) Adat előkészítés
python3 scripts/prepare_faces.py --input-root dani_pics --output-root data/processed_faces --augment-copies 1

# 2) Tanítás
python3 scripts/train.py --data-root data/processed_faces --output-dir outputs/face_dcgan --epochs 300 --batch-size 16

# 3) Web demo
streamlit run webapp/streamlit_app.py --server.port 8515""",
            language="bash",
        )
        st.success("Innen mehetsz tovább a `Generating` módba, és azonnal kipróbálhatod a modellt.")


def show_overview(run_dir: Path, history: pd.DataFrame) -> None:
    page_header("Face DCGAN Studio", "Interactive presentation surface for your full GAN project workflow.")

    raw_count = len(find_images(str(PROJECT_ROOT / "dani_pics")))
    processed_count = len(find_images(str(PROJECT_ROOT / "data/processed_faces")))
    latest = latest_epoch(history)
    fid_best, fid_epoch = best_metric_epoch(history, "fid")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Raw Images", f"{raw_count}", "Original dataset", tone="neutral")
    with c2:
        stat_card("Processed Images", f"{processed_count}", "Aligned/cropped/augmented", tone="good")
    with c3:
        stat_card("Latest Epoch", "-" if latest is None else str(latest), "Current training progress", tone="neutral")
    with c4:
        stat_card("Best FID", fmt_float(fid_best, 2), "-" if fid_epoch is None else f"at epoch {fid_epoch}", tone="good")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Project narrative")
        st.markdown(
            """
            - Personal face dataset preprocessing with optional alignment.
            - Stable DCGAN training with smoothing and regularization.
            - Objective quality tracking (FID/KID) and ablation runs.
            - Rich artifact export (samples, GIFs, plots, run summaries).
            """
        )
        st.markdown("### Technical stack")
        st.code("PyTorch | torchvision | Streamlit | Plotly | pandas", language="text")

    with right:
        gif = PROJECT_ROOT / "assets/dani_evolution.gif"
        if gif.exists():
            st.image(str(gif), caption="Training evolution")
        else:
            st.info("No showcase GIF in assets/ yet.")

    if not history.empty:
        fig = px.line(history, x="epoch", y=["d_loss", "g_loss"], color_discrete_sequence=[COLOR_SECONDARY, COLOR_PRIMARY])
        st.plotly_chart(figure_layout(fig, "Loss trajectory"), width="stretch")

        st.markdown("### Metrics Cockpit")
        g1, g2, g3 = st.columns(3)
        latest_row = history.iloc[-1]
        fid_now = latest_row.get("fid")
        kid_now = latest_row.get("kid")
        d_now = latest_row.get("d_loss")
        with g1:
            st.plotly_chart(gauge_figure(fid_now, "Current FID", 0, 250, better_low=True, accent=COLOR_PRIMARY), width="stretch")
        with g2:
            st.plotly_chart(gauge_figure(kid_now, "Current KID", 0, 0.25, better_low=True, accent=COLOR_SECONDARY), width="stretch")
        with g3:
            st.plotly_chart(gauge_figure(d_now, "Current D Loss", 0, 2.0, better_low=True, accent=COLOR_WARN), width="stretch")

        st.markdown("### Model Architecture")
        architecture_graph()


def show_story_mode(run_dir: Path) -> None:
    page_header("Story Mode", "Guided click-through flow for presentation/demo sessions.")
    steps = [
        "1) Dataset preparation",
        "2) Training dynamics",
        "3) Generated outputs",
        "4) Conclusions",
    ]
    step = st.radio("Presentation step", steps, horizontal=True)

    if step.startswith("1"):
        st.markdown("### Raw vs processed data")
        cols = st.columns(2)
        raw = find_images(str(PROJECT_ROOT / "dani_pics"))
        proc = find_images(str(PROJECT_ROOT / "data/processed_faces"))
        if raw:
            cols[0].markdown("#### Raw")
            cols[0].image(raw[:6], width="stretch")
        if proc:
            cols[1].markdown("#### Processed")
            cols[1].image(proc[:6], width="stretch")
        st.info("Pitch: controlled preprocessing reduced variance and improved training consistency.")

    elif step.startswith("2"):
        history = load_history(str(run_dir / "history.csv"))
        if history.empty:
            st.warning("No history.csv available.")
            return
        fig1 = px.line(history, x="epoch", y=["d_loss", "g_loss"], color_discrete_sequence=[COLOR_SECONDARY, COLOR_PRIMARY])
        st.plotly_chart(figure_layout(fig1, "Generator vs Discriminator loss"), width="stretch")
        if history["fid"].notna().any() or history["kid"].notna().any():
            fig2 = px.line(history, x="epoch", y=["fid", "kid"], color_discrete_sequence=[COLOR_PRIMARY, COLOR_TERTIARY])
            st.plotly_chart(figure_layout(fig2, "Objective quality metrics"), width="stretch")
        st.info("Pitch: monitored both adversarial balance and objective image quality during training.")

    elif step.startswith("3"):
        samples = sorted((run_dir / "samples").glob("epoch_*.png"))
        col1, col2, col3 = st.columns(3)
        if samples:
            anchors = [samples[0], samples[len(samples) // 2], samples[-1]]
            col1.image(str(anchors[0]), caption=anchors[0].name, width="stretch")
            col2.image(str(anchors[1]), caption=anchors[1].name, width="stretch")
            col3.image(str(anchors[2]), caption=anchors[2].name, width="stretch")
        gif = run_dir / "training_evolution.gif"
        if gif.exists():
            st.image(str(gif), caption="Evolution GIF", width="stretch")
        st.info("Pitch: visual quality and identity coherence improve as epochs progress.")

    else:
        st.markdown("### CV-ready conclusions")
        st.markdown(
            """
            - Built an end-to-end GAN system from data prep to deployment-ready demo UI.
            - Introduced objective evaluation (FID/KID) and experiment tracking.
            - Improved stability with modern adversarial training practices.
            - Added ablation protocol and visual analytics for explainable decisions.
            """
        )


def show_run_analytics(run_dir: Path, history: pd.DataFrame, run_options: list[str]) -> None:
    page_header("Run Analytics", "Deep diagnostics for one run + side-by-side comparison against others.")
    if history.empty:
        st.warning("No history.csv found for selected run.")
        return

    latest = history.iloc[-1]
    fid_best, fid_best_epoch = best_metric_epoch(history, "fid")
    kid_best, kid_best_epoch = best_metric_epoch(history, "kid")
    d_slope = trend_slope(history, "d_loss")
    g_slope = trend_slope(history, "g_loss")
    health_label, health_tone = run_health_label(fid_best)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        stat_card("Epoch", fmt_float(latest.get("epoch"), 0), "latest", tone="neutral")
    with c2:
        stat_card("D Loss", fmt_float(latest.get("d_loss"), 4), "latest", tone="neutral")
    with c3:
        stat_card("G Loss", fmt_float(latest.get("g_loss"), 4), "latest", tone="neutral")
    with c4:
        stat_card("Best FID", fmt_float(fid_best, 2), "-" if fid_best_epoch is None else f"epoch {fid_best_epoch}", tone="good")
    with c5:
        stat_card("Run Health", health_label, f"D slope {fmt_float(d_slope, 4)} | G slope {fmt_float(g_slope, 4)}", tone=health_tone)

    tab_health, tab_compare, tab_config = st.tabs(["Curves", "Compare Runs", "Run Config"])

    with tab_health:
        left, right = st.columns(2)
        with left:
            loss_fig = px.line(
                history,
                x="epoch",
                y=["d_loss", "g_loss"],
                color_discrete_sequence=[COLOR_SECONDARY, COLOR_PRIMARY],
            )
            st.plotly_chart(figure_layout(loss_fig, "Adversarial losses"), width="stretch")
        with right:
            metric_fig = px.line(
                history,
                x="epoch",
                y=["fid", "kid"],
                color_discrete_sequence=[COLOR_PRIMARY, COLOR_TERTIARY],
            )
            st.plotly_chart(figure_layout(metric_fig, "Quality metrics"), width="stretch")

        st.markdown("### Recent logs")
        st.dataframe(history.tail(15), width="stretch")

    with tab_compare:
        selected = st.multiselect("Runs to compare", run_options, default=[str(run_dir)] if str(run_dir) in run_options else run_options[:1])
        metric = st.selectbox("Comparison metric", ["d_loss", "g_loss", "fid", "kid"], index=2)
        compare_frames = []
        for run_path in selected:
            run_df = load_history(str(Path(run_path) / "history.csv"))
            if run_df.empty or metric not in run_df.columns:
                continue
            part = run_df[["epoch", metric]].copy()
            part["run"] = Path(run_path).name
            compare_frames.append(part)

        if compare_frames:
            compare_df = pd.concat(compare_frames, ignore_index=True)
            fig = px.line(compare_df, x="epoch", y=metric, color="run")
            st.plotly_chart(figure_layout(fig, f"{metric} across runs"), width="stretch")

            run_df = run_summary_dataframe(selected)
            if not run_df.empty:
                radar = go.Figure()
                # Normalize to [0,1] (for FID/KID/loss lower is better -> invert)
                for _, row in run_df.iterrows():
                    vals = np.array(
                        [
                            row.get("best_fid", np.nan),
                            row.get("best_kid", np.nan),
                            row.get("final_d_loss", np.nan),
                            row.get("final_g_loss", np.nan),
                        ],
                        dtype=float,
                    )
                    if np.isnan(vals).any():
                        continue
                    mins = np.array([0.0, 0.0, 0.0, 0.0])
                    maxs = np.array([250.0, 0.25, 2.0, 12.0])
                    score = 1.0 - np.clip((vals - mins) / (maxs - mins), 0, 1)
                    radar.add_trace(
                        go.Scatterpolar(
                            r=score.tolist() + [score[0]],
                            theta=["FID", "KID", "D loss", "G loss", "FID"],
                            fill="toself",
                            name=str(row["run"]),
                        )
                    )
                radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                    margin=dict(l=10, r=10, t=40, b=10),
                    height=420,
                )
                st.plotly_chart(radar, width="stretch")
        else:
            st.info("No valid run data for comparison.")

    with tab_config:
        config = load_train_config(str(run_dir / "train_config.json"))
        if config:
            st.json(config)
        else:
            st.info("No train_config.json found.")

        buffer = io.StringIO()
        history.to_csv(buffer, index=False)
        st.download_button("Download history.csv", data=buffer.getvalue(), file_name=f"{run_dir.name}_history.csv", mime="text/csv")

        st.code(
            f"""python3 scripts/train.py \\
  --data-root {config.get('data_root', 'data/processed_faces')} \\
  --output-dir {run_dir} \\
  --epochs {config.get('epochs', 300)} \\
  --batch-size {config.get('batch_size', 16)}""",
            language="bash",
        )

    st.caption(f"Best KID: {fmt_float(kid_best, 4)}" + ("" if kid_best_epoch is None else f" at epoch {kid_best_epoch}"))


def show_data_lab() -> None:
    page_header("Data Lab", "Explore dataset quality and class distribution before training.")
    options = [str(PROJECT_ROOT / "dani_pics"), str(PROJECT_ROOT / "data/processed_faces")]
    selected_root = st.selectbox("Dataset root", options, index=1)

    files = find_images(selected_root)
    dist = class_distribution(selected_root)
    c1, c2 = st.columns([1, 1])

    with c1:
        stat_card("Total images", str(len(files)), Path(selected_root).name, tone="neutral")
        if not dist.empty:
            bar = px.bar(dist, x="class_name", y="count", color="class_name")
            st.plotly_chart(figure_layout(bar, "Class distribution"), width="stretch")

    with c2:
        if not dist.empty:
            pie = px.pie(dist, names="class_name", values="count", hole=0.45)
            st.plotly_chart(figure_layout(pie, "Class ratio"), width="stretch")

    if not files:
        st.warning("No images found.")
        return

    st.markdown("### Gallery preview")
    mode = st.radio("Ordering", ["First N", "Random"], horizontal=True)
    n = st.slider("Preview count", min_value=8, max_value=min(64, len(files)), value=min(24, len(files)), step=4)
    preview = files[:n]
    if mode == "Random":
        rng = np.random.default_rng(42)
        idx = rng.choice(len(files), size=n, replace=False)
        preview = [files[i] for i in idx]

    cols = st.columns(6)
    for i, img in enumerate(preview):
        cols[i % 6].image(img, width="stretch")


def show_gallery(run_dir: Path) -> None:
    page_header("Generated Gallery", "Track visual evolution by epoch and inspect key artifacts.")
    samples = sorted((run_dir / "samples").glob("epoch_*.png"))

    if samples:
        idx = st.slider("Epoch sample", min_value=0, max_value=len(samples) - 1, value=len(samples) - 1)
        selected = samples[idx]
        st.image(str(selected), caption=selected.name, width="stretch")

        anchors = [samples[0], samples[len(samples) // 2], samples[-1]]
        col1, col2, col3 = st.columns(3)
        col1.image(str(anchors[0]), caption="Start", width="stretch")
        col2.image(str(anchors[1]), caption="Middle", width="stretch")
        col3.image(str(anchors[2]), caption="Latest", width="stretch")
    else:
        st.info("No sample images in this run.")

    col_a, col_b = st.columns(2)
    grid_path = run_dir / "generated_grid.png"
    gif_path = run_dir / "training_evolution.gif"
    if grid_path.exists():
        col_a.image(str(grid_path), caption="Generated grid", width="stretch")
    if gif_path.exists():
        col_b.image(str(gif_path), caption="Training evolution GIF", width="stretch")


def show_generator_studio(run_dir: Path) -> None:
    page_header("Generator Studio", "Live inference playground for custom seeds and latent settings.")
    default_weights = run_dir / "generator_final.pth"

    left, right = st.columns([1, 1.3])
    with left:
        weights_path = st.text_input("Weights path", value=str(default_weights))
        latent_dim = st.number_input("Latent dimension", min_value=32, max_value=512, value=100, step=4)
        num_images = st.slider("Number of images", min_value=4, max_value=64, value=16, step=4)
        nrow = st.slider("Grid columns", min_value=2, max_value=8, value=4)
        seed = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
        device = st.selectbox("Device", ["auto", "cpu", "mps", "cuda"], index=0)
        generate_clicked = st.button("Generate Grid", width="stretch")
        latent_clicked = st.button("Create Latent Walk", width="stretch")

    with right:
        out_dir = run_dir / "web_demo"
        out_dir.mkdir(parents=True, exist_ok=True)
        grid_out = out_dir / f"grid_seed{seed}_n{num_images}.png"
        walk_out = out_dir / f"latent_walk_seed{seed}.gif"

        if generate_clicked:
            try:
                from gan_project.generate import generate_grid

                with st.spinner("Generating grid..."):
                    generate_grid(
                        weights_path=weights_path,
                        output_path=str(grid_out),
                        latent_dim=int(latent_dim),
                        num_images=int(num_images),
                        seed=int(seed),
                        nrow=int(nrow),
                        device=device,
                    )
                st.success(f"Saved: {grid_out}")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

        if latent_clicked:
            try:
                from gan_project.viz import create_latent_interpolation_gif

                with st.spinner("Building latent walk GIF..."):
                    create_latent_interpolation_gif(
                        weights_path=weights_path,
                        output_gif=str(walk_out),
                        latent_dim=int(latent_dim),
                        steps=48,
                        rows=max(2, int(nrow)),
                        seed=int(seed),
                        fps=12,
                        device=device,
                    )
                st.success(f"Saved: {walk_out}")
            except Exception as exc:
                st.error(f"Latent walk failed: {exc}")

        if grid_out.exists():
            st.image(str(grid_out), caption="Latest generated grid", width="stretch")
        if walk_out.exists():
            st.image(str(walk_out), caption="Latest latent walk", width="stretch")


def show_ablation_arena() -> None:
    page_header("Ablation Arena", "Quantitative comparison of key hyperparameter variants.")
    summary_path = PROJECT_ROOT / "outputs/ablations/summary.csv"
    if not summary_path.exists():
        st.info("No ablation summary yet. Run the ablation script first.")
        st.code(
            "python3 scripts/run_ablation.py --data-root data/processed_faces --base-output outputs/ablations --epochs 120",
            language="bash",
        )
        return

    df = pd.read_csv(summary_path)
    st.dataframe(df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        metric = st.selectbox("Ranking metric", ["best_fid", "best_kid", "final_g_loss", "final_d_loss"], index=0)
        sorted_df = df.sort_values(metric, ascending=True)
        fig = px.bar(sorted_df, x="run", y=metric, color="run")
        st.plotly_chart(figure_layout(fig, f"Run ranking by {metric}"), width="stretch")
    with c2:
        if {"best_fid", "best_kid", "run"}.issubset(df.columns):
            scatter = px.scatter(
                df,
                x="best_fid",
                y="best_kid",
                color="run",
                size=df["batch_size"].astype(float) if "batch_size" in df.columns else None,
                hover_name="run",
            )
            st.plotly_chart(figure_layout(scatter, "FID vs KID trade-off"), width="stretch")

    if {"best_fid", "best_kid", "final_d_loss", "final_g_loss", "run"}.issubset(df.columns):
        st.markdown("### Performance matrix")
        matrix_df = df[["run", "best_fid", "best_kid", "final_d_loss", "final_g_loss"]].set_index("run")
        heat = px.imshow(matrix_df.T, aspect="auto", color_continuous_scale="YlOrRd")
        st.plotly_chart(figure_layout(heat, "Metric heatmap"), width="stretch")


def show_command_center(run_dir: Path) -> None:
    page_header("Command Center", "Production-ready command snippets for live demos and quick reruns.")
    st.markdown("### 1) Data preparation")
    st.code(
        "python3 scripts/prepare_faces.py --input-root dani_pics --output-root data/processed_faces --augment-copies 1",
        language="bash",
    )

    st.markdown("### 2) Full training with metrics")
    st.code(
        f"""python3 scripts/train.py \\
  --data-root data/processed_faces \\
  --output-dir {run_dir} \\
  --epochs 300 \\
  --batch-size 16 \\
  --eval-every 25 \\
  --eval-num-images 256""",
        language="bash",
    )

    st.markdown("### 3) Visual analytics outputs")
    st.code(
        f"""python3 scripts/plot_history.py --history {run_dir}/history.csv --output {run_dir}/history_plot.png
python3 scripts/make_gif.py --samples-dir {run_dir}/samples --output {run_dir}/training_evolution.gif
python3 scripts/latent_walk.py --weights {run_dir}/generator_final.pth --output {run_dir}/latent_walk.gif""",
        language="bash",
    )

    st.markdown("### 4) Ablation study")
    st.code(
        "python3 scripts/run_ablation.py --data-root data/processed_faces --base-output outputs/ablations --epochs 120",
        language="bash",
    )


def main() -> None:
    st.set_page_config(page_title="Face DCGAN Studio", layout="wide")
    load_css()

    st.sidebar.markdown("## Face DCGAN Studio")
    app_mode = st.sidebar.radio("Mode", ["GAN Intro", "Generating", "Developer mode"], index=0)
    cinematic = st.sidebar.toggle("Cinematic mode", value=True)
    if cinematic:
        st.markdown("<div class='cinematic-overlay'></div>", unsafe_allow_html=True)

    run_options = discover_run_dirs(str(PROJECT_ROOT / "outputs"))
    if not run_options:
        run_options = [str(PROJECT_ROOT / "outputs/face_dcgan")]

    default_run = str(PROJECT_ROOT / "outputs/face_dcgan")
    if app_mode == "GAN Intro":
        show_gan_intro()
    elif app_mode == "Generating":
        show_user_experience(default_run=Path(default_run))
    else:
        selected_run = st.sidebar.selectbox(
            "Active run",
            run_options,
            index=run_options.index(default_run) if default_run in run_options else 0,
        )
        page = st.sidebar.radio(
            "Section",
            [
                "Executive Overview",
                "Story Mode",
                "Run Analytics",
                "Data Lab",
                "Generated Gallery",
                "Generator Studio",
                "Ablation Arena",
                "Command Center",
            ],
        )

        run_dir = Path(selected_run)
        history = load_history(str(run_dir / "history.csv"))
        try:
            run_display = str(run_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            run_display = str(run_dir)
        st.sidebar.markdown(
            f"""
            <div class="sidebar-meta">
                <div class="sidebar-meta-title">Active Run</div>
                <div class="sidebar-meta-path">{run_display}</div>
                <div class="sidebar-meta-rows">History rows: {len(history)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if page == "Executive Overview":
            show_overview(run_dir=run_dir, history=history)
        elif page == "Story Mode":
            show_story_mode(run_dir=run_dir)
        elif page == "Run Analytics":
            show_run_analytics(run_dir=run_dir, history=history, run_options=run_options)
        elif page == "Data Lab":
            show_data_lab()
        elif page == "Generated Gallery":
            show_gallery(run_dir=run_dir)
        elif page == "Generator Studio":
            show_generator_studio(run_dir=run_dir)
        elif page == "Ablation Arena":
            show_ablation_arena()
        else:
            show_command_center(run_dir=run_dir)


if __name__ == "__main__":
    main()
