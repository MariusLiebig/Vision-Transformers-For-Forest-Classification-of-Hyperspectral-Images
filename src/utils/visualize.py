"""Plot helpers for confusion matrices and classification maps."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_PALETTE = [
    "#000000",
    "#1137e4",
    "#d9d76a",
    "#b83737",
    "#d7dbdb",
    "#FFFFFF",
    "#807e7e",

    "#00661a",
    "#5ebe7c",
    "#a65628",
    "#0fb2cf",

    "#5ebe7c",
    "#0f0f0f",
    "#f781bf",
    "#999999",
    "#ffff33",
    "#e6a9024b",
    "#66c2a5",
    "#b98f98",

]


def _make_cmap_norm(n_classes: int):
    """Return a colormap and norm for n_classes discrete values."""
    colors = [_PALETTE[i] if i < len(_PALETTE) else "#cccccc" for i in range(n_classes)]
    cmap = mcolors.ListedColormap(colors, name="drone_classes")
    boundaries = np.arange(-0.5, n_classes)
    norm = mcolors.BoundaryNorm(boundaries, ncolors=n_classes)
    return cmap, norm

from typing import Optional, List

def _parse_ignore_labels(value) -> Optional[List[int]]:
    if value is None:
        return None

    if isinstance(value, int):
        return [value]

    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
        return [int(x.strip()) for x in value.split(",") if x.strip()]

    return [int(x) for x in value]

_DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2].parent / "data" / "raw"
_TIMESTAMP_RE = re.compile(r"T\d{2}-\d{2}-\d{2}Z")


def _find_raw_capture_dir(scene_name: str, raw_dir: Path) -> Optional[Path]:
    """Locate the raw-product folder for scene_name by matching the capture timestamp token."""
    if not raw_dir.is_dir():
        return None
    m = _TIMESTAMP_RE.search(scene_name)
    if not m:
        return None
    token = m.group(0)
    matches = sorted(p for p in raw_dir.iterdir() if p.is_dir() and token in p.name)
    return matches[0] if matches else None


def load_scene_latlon(
    scene_name: str,
    H: int,
    W: int,
    raw_dir: Optional[os.PathLike] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Best-effort load of per-pixel (lat, lon) grids for a capture."""
    raw_dir = Path(raw_dir) if raw_dir is not None else Path(
        os.environ.get("VIT_RAW_DIR", _DEFAULT_RAW_DIR)
    )
    try:
        cap_dir = _find_raw_capture_dir(scene_name, raw_dir)
        if cap_dir is None:
            return None, None
        proc = cap_dir / "processing-temp"
        lat_p, lon_p = proc / "latitudes.dat", proc / "longitudes.dat"
        if not (lat_p.is_file() and lon_p.is_file()):
            return None, None
        lat = np.fromfile(lat_p, dtype=np.float32)
        lon = np.fromfile(lon_p, dtype=np.float32)
        if lat.size != H * W or lon.size != H * W:
            return None, None
        return lat.reshape(H, W), lon.reshape(H, W)
    except Exception:
        return None, None


def save_confusion_matrix(
    cm: np.ndarray,
    out_path: str,
    class_names: Optional[list] = None,
    normalize: bool = False,
    title: Optional[str] = None,
    ignore_labels: Optional[List[int]] = None,
) -> str:
    """Render a confusion matrix to out_path."""
    cm = np.asarray(cm)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            data = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)
        fmt = "{:.2f}"
        vmax = 1.0
    else:
        data = cm
        fmt = "{:d}"
        vmax = float(cm.max()) if cm.size else 1.0

    ignore_labels = _parse_ignore_labels(ignore_labels) or []

    n = cm.shape[0]
    annot_fontsize  = int(np.clip(round(60.0 / max(n, 1)), 8, 18))
    label_fontsize  = int(np.clip(round(50.0 / max(n, 1)), 9, 16))
    title_fontsize  = int(np.clip(round(55.0 / max(n, 1)), 10, 16))
    fig_side = max(8.0, 8.0 * (6.0 / max(n, 6)))
    fig, ax = plt.subplots(figsize=(fig_side, fig_side * 0.875))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax if vmax > 0 else 1)
    ax.set_title(
        title
        if title is not None
        else ("Confusion matrix (row-normalized)" if normalize else "Confusion matrix"),
        fontsize=title_fontsize,
    )
    ticks = np.arange(n)
    if class_names is not None:
        labels = [
            str(name) for i, name in enumerate(class_names)
            if i not in ignore_labels
        ]
    else:
        labels = [str(i) for i in range(n)]

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    print(labels)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=label_fontsize)
    ax.set_yticklabels(labels, rotation=0, va="center", fontsize=label_fontsize)
    ax.set_xlabel("Predicted label", fontsize=label_fontsize)
    ax.set_ylabel("True label", fontsize=label_fontsize)
    thresh = vmax / 2.0 if vmax > 0 else 0.5
    for i in range(n):
        for j in range(n):
            val = data[i, j]
            ax.text(
                j, i, fmt.format(int(cm[i, j]) if not normalize else val),
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=annot_fontsize,
            )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _apply_geo_axis(ax, lat, lon, *, with_ylabel: bool, n_ticks: int = 5) -> None:
    """Label ax with longitude (x) / latitude (y) sampled along the centre row/column."""
    H, W = lat.shape[:2]
    cr, cc = H // 2, W // 2
    xt = np.linspace(0, W - 1, n_ticks).round().astype(int)
    yt = np.linspace(0, H - 1, n_ticks).round().astype(int)
    ax.set_xticks(xt + 0.5)
    ax.set_xticklabels([f"{lon[cr, c]:.2f}" for c in xt], fontsize=7, rotation=45,
                       ha="right")
    ax.set_xlabel("Longitude (°E)", fontsize=8)
    if with_ylabel:
        ax.set_yticks(yt + 0.5)
        ax.set_yticklabels([f"{lat[r, cc]:.2f}" for r in yt], fontsize=7)
        ax.set_ylabel("Latitude (°N)", fontsize=8)
    else:
        ax.set_yticks([])


def save_classification_map(
    pred_map: np.ndarray,
    out_path: str,
    gt_map: Optional[np.ndarray] = None,
    class_names = None,
    show_correctness: bool = False,
    lat: Optional[np.ndarray] = None,
    lon: Optional[np.ndarray] = None,
) -> str:
    """Render a classification map (and optionally a GT map side-by-side)."""
    n_classes = max(2, int(pred_map.max()) + 1)
    if gt_map is not None:
        n_classes = max(n_classes, int(gt_map.max()) + 1)

    cmap, norm = _make_cmap_norm(n_classes)

    legend_patches = []
    if class_names is not None:
        for idx in range(1, n_classes):
            if idx < len(class_names):
                label = class_names[idx]
            else:
                label = str(idx)
            color = _PALETTE[idx] if idx < len(_PALETTE) else "#cccccc"
            legend_patches.append(mpatches.Patch(color=color, label=f"{idx}: {label}"))

    want_correct = show_correctness and gt_map is not None
    if gt_map is not None:
        ncols = 3 if want_correct else 2
        H, W = gt_map.shape[:2]
        panel_h = 6.0
        panel_w = float(np.clip(panel_h * ((W / 3.0) / max(H, 1)), 2.0, 9.0))
        fig, axes = plt.subplots(1, ncols, figsize=(ncols * panel_w, panel_h))
        axes = np.atleast_1d(axes)
        extent = [0, W, H, 0]
        axes[0].imshow(gt_map[:, ::3], cmap=cmap, norm=norm,
                       interpolation="nearest", extent=extent, aspect="auto")
        axes[0].set_title("Ground truth")
        axes[1].imshow(pred_map[:, ::3], cmap=cmap, norm=norm,
                       interpolation="nearest", extent=extent, aspect="auto")
        axes[1].set_title("Prediction")
        if want_correct:
            labelled = gt_map > 0
            correct = labelled & (gt_map == pred_map)
            corr_map = np.zeros_like(gt_map)
            corr_map[labelled & ~correct] = 1
            corr_map[correct] = 2
            corr_cmap = mcolors.ListedColormap(["#000000", "#d62728", "#2ca02c"])
            corr_norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], corr_cmap.N)
            axes[2].imshow(corr_map[:, ::3], cmap=corr_cmap, norm=corr_norm,
                           interpolation="nearest", extent=extent, aspect="auto")
            axes[2].set_title("Correct (background→background counts correct)")
            axes[2].legend(
                handles=[mpatches.Patch(color="#2ca02c", label="correct"),
                         mpatches.Patch(color="#d62728", label="incorrect")],
                loc="lower right", fontsize=7, framealpha=0.8,
            )
        geo = (
            lat is not None and lon is not None
            and lat.shape[:2] == (H, W) and lon.shape[:2] == (H, W)
        )
        for i, ax in enumerate(axes):
            if geo:
                _apply_geo_axis(ax, lat, lon, with_ylabel=(i == 0))
            else:
                ax.set_xlabel("Column (px)")
                if i == 0:
                    ax.set_ylabel("Row (px)")
                else:
                    ax.set_yticks([])
                ax.tick_params(labelsize=8)
        fig.subplots_adjust(wspace=0.18 if geo else 0.12)
        if legend_patches:
            ncol = len(legend_patches)
            fig.legend(
                handles=legend_patches,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=ncol,
                fontsize=8,
                frameon=False,
            )
    else:
        fig, ax = plt.subplots(figsize=(7, 6))
        H, W = pred_map.shape[:2]
        ax.imshow(pred_map[:, ::3], cmap=cmap, norm=norm, interpolation="nearest",
                  extent=[0, W, H, 0], aspect="auto")
        ax.set_title("Prediction")
        if lat is not None and lon is not None and lat.shape[:2] == (H, W):
            _apply_geo_axis(ax, lat, lon, with_ylabel=True)
        else:
            ax.set_xlabel("Column (px)")
            ax.set_ylabel("Row (px)")
            ax.tick_params(labelsize=8)
        if legend_patches:
            ncol = len(legend_patches)
            fig.legend(
                handles=legend_patches,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=ncol,
                fontsize=8,
                frameon=False,
            )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out_path
