#!/usr/bin/env python
"""Interactive pixel-labeling tool for a raw HSI cube.

Run ``python label_tool.py`` to open a matplotlib window in the browser
where you paint class labels onto a scene by clicking/dragging the mouse.
Switch the background between a CIR false-colour composite, NDVI, and a
single grayscale band; pick a class from the radio buttons; left-click to
paint, right-click to erase. Labels are saved to the output directory as a
uint8 .npy array (0 = unlabeled), a transparent overlay PNG, and a JSON
legend — on "Save" and automatically when the window is closed.

Override defaults via CLI flags, e.g.:

    python label_tool.py --hdr /path/to/scene.hdr --band 145 \\
        --rows 28000 28745 --out-dir labels_out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("WebAgg")
matplotlib.rcParams["webagg.address"] = "127.0.0.1"
matplotlib.rcParams["webagg.port"] = 8988
matplotlib.rcParams["webagg.open_in_browser"] = False

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.widgets import RadioButtons, Slider, Button


# Class id 0 is "unlabeled"; each class id is its index in this list.
CLASSES: list[tuple[str, str]] = [
    ("unlabeled",        "#00000000"),
    ("agriculture",      "#e6c200"),
    ("other vegetation", "#7fbf3f"),
    ("water",            "#1f77b4"),
    ("road",             "#7f7f7f"),
    ("pine",             "#2ca02c"),
    ("deciduous",        "#d62728"),
    ("spruce",           "#17becf"),
    ("marsh",            "#9467bd"),
    ("logging field",    "#ff7f0e"),
]


def _hex_to_rgba(h: str) -> tuple[float, float, float, float]:
    h = h.lstrip("#")
    if len(h) == 8:
        r, g, b, a = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4, 6))
    else:
        r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        a = 1.0
    return r, g, b, a


def _build_cmap() -> tuple[ListedColormap, BoundaryNorm]:
    """Build a discrete colormap and norm mapping each class id to its color."""
    colors = [_hex_to_rgba(c) for _, c in CLASSES]
    cmap = ListedColormap(colors)
    bounds = np.arange(len(CLASSES) + 1) - 0.5
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def _percentile_stretch(band: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """Clip to [lo, hi] percentile and scale to [0, 1] float32."""
    p_lo, p_hi = np.percentile(band, lo), np.percentile(band, hi)
    if p_hi <= p_lo:
        return np.zeros_like(band, dtype=np.float32)
    return np.clip((band - p_lo) / (p_hi - p_lo), 0.0, 1.0).astype(np.float32)


def _nearest_band(wavelengths: np.ndarray, target_nm: float) -> int:
    """Return band index whose wavelength is closest to target_nm."""
    return int(np.argmin(np.abs(wavelengths - target_nm)))


def _load_views(hdr_path: str, band: int,
               rows: tuple[int, int] | None) -> tuple[dict, float | None, str]:
    """Load CIR, NDVI, and single-band grayscale views from an ENVI BIL cube."""
    from hsi_pipeline.envi import parse_hdr
    from hsi_pipeline.radiometric import open_bil, load_dark

    hdr_path = Path(hdr_path)
    raw_path = hdr_path.with_suffix(".raw")

    hdr = parse_hdr(hdr_path)
    cube = open_bil(raw_path, hdr)
    dark = load_dark(cube, hdr)

    r0, r1 = (rows[0], rows[1]) if rows is not None else (0, int(hdr["lines"]))

    patch = cube[r0:r1].astype(np.float32)
    if dark is not None:
        patch -= dark[np.newaxis]
    np.clip(patch, 0, None, out=patch)
    patch = patch.transpose(0, 2, 1)

    wavelengths = np.array(hdr.get("wavelength", []))
    if wavelengths.size == 0:
        raise RuntimeError("HDR file contains no 'wavelength' field.")

    wl = float(wavelengths[band]) if 0 <= band < len(wavelengths) else None

    cir_r = _nearest_band(wavelengths, 800)
    cir_g = _nearest_band(wavelengths, 717)
    cir_b = _nearest_band(wavelengths, 550)
    ndvi_nir = _nearest_band(wavelengths, 800)
    ndvi_red = _nearest_band(wavelengths, 670)

    cir = np.stack([
        _percentile_stretch(patch[:, :, cir_r]),
        _percentile_stretch(patch[:, :, cir_g]),
        _percentile_stretch(patch[:, :, cir_b]),
    ], axis=-1)

    nir = patch[:, :, ndvi_nir].astype(np.float64)
    red = patch[:, :, ndvi_red].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = np.where((nir + red) > 0, (nir - red) / (nir + red), np.nan)

    band_key = f"Band {band}"
    views = {
        "CIR":    cir,
        "NDVI":   ndvi,
        band_key: patch[:, :, band].copy(),
    }
    return views, wl, band_key


class LabelTool:
    """Matplotlib GUI that paints, displays, and saves a per-pixel label map."""

    def __init__(self, views: dict, band_view_key: str, out_dir: Path,
                 wavelength: float | None, band: int, rows: tuple[int, int] | None = None,
                 brush: int = 5, alpha: float = 0.5) -> None:
        self.views = views
        self.band_view_key = band_view_key
        self.active_view = "CIR"
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.wavelength = wavelength
        self.band = band
        self.rows = rows

        h, w = next(iter(views.values())).shape[:2]
        self.labels = np.zeros((h, w), dtype=np.uint8)
        # Resume from a previously saved label map if one matches.
        prev = self.out_dir / "labels.npy"
        if prev.exists():
            try:
                arr = np.load(prev)
                if arr.shape == self.labels.shape and arr.dtype == np.uint8:
                    self.labels = arr
                    print(f"Loaded existing labels from {prev}")
                else:
                    print(f"Ignoring {prev}: shape/dtype mismatch")
            except Exception as e:
                print(f"Could not load {prev}: {e}")

        self.cmap, self.norm = _build_cmap()
        self.current_class = 1
        self.brush_radius = max(1, int(brush))
        self.alpha = float(alpha)

        self._undo_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._stroke_changes: dict[tuple[int, int], int] | None = None
        self._mouse_button: int | None = None

        self._build_figure()

    def _build_figure(self) -> None:
        """Create the image axes, label overlay, and all control widgets."""
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_axes([0.05, 0.08, 0.70, 0.86])

        self.bg = self.ax.imshow(
            self.views["CIR"], interpolation="nearest", zorder=0,
        )
        self.overlay = self.ax.imshow(
            self.labels, cmap=self.cmap, norm=self.norm,
            interpolation="nearest", alpha=self.alpha, zorder=1,
        )
        self.ax.set_xlabel("Column (pixels)")
        self.ax.set_ylabel("Row (pixels)")
        self._update_title()

        # ---- Class radio buttons ----
        ax_radio = self.fig.add_axes([0.78, 0.40, 0.20, 0.54])
        ax_radio.set_title("Class", fontsize=10)
        labels_for_radio = [name for name, _ in CLASSES]
        self.radio = RadioButtons(ax_radio, labels_for_radio,
                                  active=self.current_class)
        # The swatch attribute name varies across matplotlib versions, so
        # color the swatches if present and always color the label text.
        circles = getattr(self.radio, "circles", None)
        if circles is not None:
            for circle, (_, hex_color) in zip(circles, CLASSES):
                r, g, b, a = _hex_to_rgba(hex_color)
                if a == 0.0:
                    circle.set_facecolor("white")
                    circle.set_edgecolor("black")
                else:
                    circle.set_facecolor((r, g, b, 1.0))
        for txt, (_, hex_color) in zip(self.radio.labels, CLASSES):
            r, g, b, a = _hex_to_rgba(hex_color)
            if a > 0.0:
                txt.set_color((r * 0.6, g * 0.6, b * 0.6))
        self.radio.on_clicked(self._on_class_change)

        # ---- Brush slider ----
        ax_brush = self.fig.add_axes([0.80, 0.30, 0.16, 0.03])
        self.s_brush = Slider(ax_brush, "Brush", 1, 50,
                              valinit=self.brush_radius, valstep=1)
        self.s_brush.on_changed(self._on_brush_change)

        # ---- Alpha slider ----
        ax_alpha = self.fig.add_axes([0.80, 0.24, 0.16, 0.03])
        self.s_alpha = Slider(ax_alpha, "Alpha", 0.0, 1.0, valinit=self.alpha)
        self.s_alpha.on_changed(self._on_alpha_change)

        # ---- Buttons ----
        ax_save = self.fig.add_axes([0.80, 0.16, 0.07, 0.05])
        ax_undo = self.fig.add_axes([0.89, 0.16, 0.07, 0.05])
        ax_clear = self.fig.add_axes([0.80, 0.09, 0.16, 0.05])
        self.b_save = Button(ax_save, "Save")
        self.b_undo = Button(ax_undo, "Undo")
        self.b_clear = Button(ax_clear, "Clear all")
        self.b_save.on_clicked(lambda _e: self.save())
        self.b_undo.on_clicked(lambda _e: self.undo())
        self.b_clear.on_clicked(lambda _e: self.clear_all())

        # ---- View toggle buttons ----
        ax_cir  = self.fig.add_axes([0.76, 0.02, 0.055, 0.05])
        ax_ndvi = self.fig.add_axes([0.82, 0.02, 0.055, 0.05])
        ax_band = self.fig.add_axes([0.88, 0.02, 0.055, 0.05])
        self.b_cir  = Button(ax_cir,  "CIR",              color="0.75")
        self.b_ndvi = Button(ax_ndvi, "NDVI",             color="0.95")
        self.b_band = Button(ax_band, self.band_view_key,  color="0.95")
        self.b_cir.on_clicked(lambda _e: self._switch_view("CIR"))
        self.b_ndvi.on_clicked(lambda _e: self._switch_view("NDVI"))
        self.b_band.on_clicked(lambda _e: self._switch_view(self.band_view_key))

        # ---- Mouse / window events ----
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _update_title(self) -> None:
        if self.active_view == "CIR":
            txt = "Label tool — CIR  (R=800 nm  G=717 nm  B=550 nm)  trees → red/magenta"
        elif self.active_view == "NDVI":
            data = self.views["NDVI"]
            lo = float(np.nanpercentile(data, 2))
            hi = float(np.nanpercentile(data, 98))
            txt = f"Label tool — NDVI  [{lo:.2f}, {hi:.2f}] autoscaled  dense canopy → green"
        else:
            wl_txt = (f"  wl={self.wavelength:.1f} nm"
                      if self.wavelength is not None else "")
            txt = f"Label tool — {self.active_view}{wl_txt}"
        self.ax.set_title(txt)

    def _switch_view(self, mode: str) -> None:
        """Swap the background image to CIR, NDVI, or the grayscale band."""
        if mode not in self.views:
            return
        self.active_view = mode
        data = self.views[mode]

        self.bg.remove()
        if mode == "CIR":
            self.bg = self.ax.imshow(
                data, interpolation="nearest", zorder=0,
            )
            self.b_cir.ax.set_facecolor("0.75")
            self.b_ndvi.ax.set_facecolor("0.95")
            self.b_band.ax.set_facecolor("0.95")
        elif mode == "NDVI":
            lo = float(np.nanpercentile(data, 2))
            hi = float(np.nanpercentile(data, 98))
            self.bg = self.ax.imshow(
                data, cmap="RdYlGn", vmin=lo, vmax=hi,
                interpolation="nearest", zorder=0,
            )
            self.b_cir.ax.set_facecolor("0.95")
            self.b_ndvi.ax.set_facecolor("0.75")
            self.b_band.ax.set_facecolor("0.95")
        else:
            vmax = float(np.nanpercentile(data, 99))
            self.bg = self.ax.imshow(
                data, cmap="viridis", vmin=0, vmax=vmax,
                interpolation="nearest", zorder=0,
            )
            self.b_cir.ax.set_facecolor("0.95")
            self.b_ndvi.ax.set_facecolor("0.95")
            self.b_band.ax.set_facecolor("0.75")

        self.overlay.set_zorder(1)
        self._update_title()
        self.fig.canvas.draw_idle()

    def _on_class_change(self, label: str) -> None:
        for i, (name, _) in enumerate(CLASSES):
            if name == label:
                self.current_class = i
                return

    def _on_brush_change(self, val: float) -> None:
        self.brush_radius = max(1, int(val))

    def _on_alpha_change(self, val: float) -> None:
        self.alpha = float(val)
        self.overlay.set_alpha(self.alpha)
        self.fig.canvas.draw_idle()

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None:
            return
        if event.button not in (1, 3):
            return
        self._mouse_button = event.button
        self._stroke_changes = {}
        self._paint(event.xdata, event.ydata)

    def _on_motion(self, event) -> None:
        if (self._mouse_button is None or event.inaxes is not self.ax
                or event.xdata is None):
            return
        self._paint(event.xdata, event.ydata)

    def _on_release(self, event) -> None:
        if self._mouse_button is None:
            return
        # Commit the whole stroke as a single undo entry (cap history at 50).
        if self._stroke_changes:
            rs = np.fromiter((rc[0] for rc in self._stroke_changes), dtype=np.int32)
            cs = np.fromiter((rc[1] for rc in self._stroke_changes), dtype=np.int32)
            old = np.fromiter(self._stroke_changes.values(), dtype=np.uint8)
            self._undo_stack.append((rs, cs, old))
            if len(self._undo_stack) > 50:
                self._undo_stack.pop(0)
        self._mouse_button = None
        self._stroke_changes = None

    def _on_close(self, _event) -> None:
        try:
            self.save()
        except Exception as e:
            print(f"Auto-save on close failed: {e}")

    def _paint(self, xdata: float, ydata: float) -> None:
        """Stamp a circular brush of the current class onto the label map."""
        col = int(round(xdata))
        row = int(round(ydata))
        h, w = self.labels.shape
        r = self.brush_radius

        r0 = max(0, row - r)
        r1 = min(h, row + r + 1)
        c0 = max(0, col - r)
        c1 = min(w, col + r + 1)
        if r0 >= r1 or c0 >= c1:
            return

        rr, cc = np.ogrid[r0:r1, c0:c1]
        mask = (rr - row) ** 2 + (cc - col) ** 2 <= r * r
        if not mask.any():
            return

        new_value = self.current_class if self._mouse_button == 1 else 0

        sub = self.labels[r0:r1, c0:c1]
        # Record each pixel's original value once so undo can restore it.
        changed_idx = np.argwhere(mask & (sub != new_value))
        if changed_idx.size == 0:
            return
        if self._stroke_changes is not None:
            for dr, dc in changed_idx:
                key = (int(r0 + dr), int(c0 + dc))
                if key not in self._stroke_changes:
                    self._stroke_changes[key] = int(sub[dr, dc])

        sub[mask] = new_value
        self.overlay.set_data(self.labels)
        self.fig.canvas.draw_idle()

    def undo(self) -> None:
        """Revert the most recent brush stroke."""
        if not self._undo_stack:
            print("Nothing to undo.")
            return
        rs, cs, old = self._undo_stack.pop()
        self.labels[rs, cs] = old
        self.overlay.set_data(self.labels)
        self.fig.canvas.draw_idle()

    def clear_all(self) -> None:
        """Wipe every label after a console confirmation prompt."""
        try:
            ans = input("Clear ALL labels? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans != "y":
            print("Clear cancelled.")
            return
        rs, cs = np.nonzero(self.labels)
        if rs.size:
            old = self.labels[rs, cs].copy()
            self._undo_stack.append((rs.astype(np.int32),
                                     cs.astype(np.int32), old))
        self.labels.fill(0)
        self.overlay.set_data(self.labels)
        self.fig.canvas.draw_idle()

    def save(self) -> None:
        """Write the label map as .npy, a transparent overlay PNG, and a JSON legend."""
        npy_path = self.out_dir / f"labels_{self.rows[0]}_{self.rows[1]}.npy" if self.rows else self.out_dir / "labels.npy"
        png_path = self.out_dir / f"labels_{self.rows[0]}_{self.rows[1]}.png" if self.rows else self.out_dir / "labels.png"
        legend_path = self.out_dir / f"labels_legend_{self.rows[0]}_{self.rows[1]}.json" if self.rows else self.out_dir / "labels_legend.json"

        np.save(npy_path, self.labels)

        rgba = self.cmap(self.norm(self.labels))
        rgba[self.labels == 0, 3] = 0.0
        plt.imsave(png_path, rgba)

        legend = {
            "classes": [
                {"id": i, "name": name, "color": hex_color}
                for i, (name, hex_color) in enumerate(CLASSES)
            ],
            "image_shape": list(self.labels.shape),
            "band": self.band,
            "wavelength_nm": self.wavelength,
        }
        legend_path.write_text(json.dumps(legend, indent=2))

        print(f"Saved: {npy_path}")
        print(f"Saved: {png_path}")
        print(f"Saved: {legend_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--hdr",
        default="/home/_shared/ARIEL/Shared/Drone_Dataset_H25/"
                "Skaun_Forest_2072029/capture/Skaun_Forest_2072029.hdr",
        help="Path to the ENVI .hdr file (default matches test.py).",
    )
    ap.add_argument("--band", type=int, default=145,
                    help="0-indexed band to display (default: 145).")
    ap.add_argument("--rows", type=int, nargs=2, metavar=("R0", "R1"),
                    default=[28000, 28745],
                    help="Row window [r0, r1) to load. Use --rows -1 -1 "
                         "to load the full cube.")
    ap.add_argument("--out-dir", default="labels_out",
                    help="Directory where labels.npy / labels.png / "
                         "labels_legend.json are written.")
    ap.add_argument("--brush", type=int, default=5,
                    help="Initial brush radius in pixels (default: 5).")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="Initial overlay opacity (default: 0.5).")
    args = ap.parse_args()

    rows: tuple[int, int] | None
    if args.rows == [-1, -1]:
        rows = None
    else:
        rows = (int(args.rows[0]), int(args.rows[1]))

    views, wl, band_key = _load_views(args.hdr, args.band, rows)
    shape = next(iter(views.values())).shape[:2]
    print(f"Loaded views {list(views.keys())} — spatial shape {shape} from {args.hdr}")

    tool = LabelTool(views, band_key, Path(args.out_dir), wl, args.band, args.rows,
                     brush=args.brush, alpha=args.alpha)
    plt.show()


if __name__ == "__main__":
    main()
