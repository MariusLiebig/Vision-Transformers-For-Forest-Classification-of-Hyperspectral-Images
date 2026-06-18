"""Soft-label variant of the Drone hyperspectral DataModule."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.drone import _list_npy, _load_cube
from src.data.indian_pines import (
    _Sample,
    l2_normalize_spectrum,
    mirror_pad,
    normalize_cube,
    stratified_split,
)


def spatial_disjoint_split(
    scenes: List[dict],
    hard_labels: np.ndarray,
    num_classes: int,
    block_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    buffer: int,
    match_train_distribution: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split labelled pixels by spatial tiles on a per-cube basis into train/val/test."""
    from scipy.ndimage import maximum_filter

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    total = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if total <= 0:
        raise ValueError(
            "spatial split ratios must sum to a positive value, got "
            f"train={train_ratio} val={val_ratio} test={test_ratio}"
        )
    p_train = float(train_ratio) / total
    p_val = float(val_ratio) / total

    rng = np.random.default_rng(int(seed))
    train_global: List[np.ndarray] = []
    val_global: List[np.ndarray] = []
    test_global: List[np.ndarray] = []

    for scene in scenes:
        s = int(scene["sample_start"])
        e = int(scene["sample_end"])
        if s == e:
            continue
        rows = np.asarray(scene["local_rows"], dtype=np.int64)
        cols = np.asarray(scene["local_cols"], dtype=np.int64)
        H = int(scene["H"])
        W = int(scene["W"])
        local_hard = hard_labels[s:e]

        n_rows = (H + block_size - 1) // block_size
        n_cols = (W + block_size - 1) // block_size
        u = rng.random(n_rows * n_cols)
        tile_assign = np.where(
            u < p_train, 0, np.where(u < p_train + p_val, 1, 2)
        ).astype(np.int8)
        tile_idx = (rows // block_size) * n_cols + (cols // block_size)
        pix_assign = tile_assign[tile_idx]

        train_mask = pix_assign == 0
        val_mask = pix_assign == 1
        test_mask = pix_assign == 2

        if buffer > 0 and train_mask.any() and (val_mask.any() or test_mask.any()):
            train_img = np.zeros((H, W), dtype=bool)
            train_img[rows[train_mask], cols[train_mask]] = True
            forbidden = maximum_filter(train_img, size=2 * int(buffer) + 1)
            in_forbidden = forbidden[rows, cols]
            val_mask &= ~in_forbidden
            test_mask &= ~in_forbidden

        train_local = np.where(train_mask)[0]
        val_local = np.where(val_mask)[0]
        test_local = np.where(test_mask)[0]

        if match_train_distribution and len(train_local) > 0:
            train_counts = np.bincount(
                local_hard[train_local], minlength=num_classes
            ).astype(np.float64)
            train_total = train_counts.sum()
            if train_total > 0:
                train_props = train_counts / train_total

                def _resample(local_idx: np.ndarray) -> np.ndarray:
                    if len(local_idx) == 0:
                        return local_idx
                    cls = local_hard[local_idx]
                    avail = np.bincount(cls, minlength=num_classes)
                    scale = float(len(local_idx))
                    for c in range(num_classes):
                        if train_props[c] > 0:
                            scale = min(scale, avail[c] / train_props[c])
                    if scale <= 0:
                        return np.array([], dtype=np.int64)
                    out: List[np.ndarray] = []
                    for c in range(num_classes):
                        if train_props[c] <= 0:
                            continue
                        n_take = int(round(train_props[c] * scale))
                        n_take = min(n_take, int(avail[c]))
                        if n_take <= 0:
                            continue
                        c_idx = local_idx[cls == c]
                        chosen = rng.choice(c_idx, size=n_take, replace=False)
                        out.append(chosen)
                    if not out:
                        return np.array([], dtype=np.int64)
                    return np.concatenate(out)

                val_local = _resample(val_local)
                test_local = _resample(test_local)

        if len(train_local):
            train_global.append(s + train_local)
        if len(val_local):
            val_global.append(s + val_local)
        if len(test_local):
            test_global.append(s + test_local)

    def _cat(parts: List[np.ndarray]) -> np.ndarray:
        if not parts:
            return np.array([], dtype=np.int64)
        return np.concatenate(parts).astype(np.int64)

    return _cat(train_global), _cat(val_global), _cat(test_global)


def spatial_kfold_split(
    scenes: List[dict],
    hard_labels: np.ndarray,
    num_classes: int,
    block_size: int,
    n_folds: int,
    fold: int,
    buffer: int,
    val_ratio: float,
    match_train_distribution: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spatially-grouped k-fold split for one ``fold`` (0-based), returning train/val/test global indices."""
    from scipy.ndimage import maximum_filter

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if not (0 <= fold < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")

    rng_group = np.random.default_rng(int(seed))
    rng_val = np.random.default_rng(int(seed) + 100_000 + int(fold))

    train_global: List[np.ndarray] = []
    val_global: List[np.ndarray] = []
    test_global: List[np.ndarray] = []

    for scene in scenes:
        s = int(scene["sample_start"])
        e = int(scene["sample_end"])
        if s == e:
            continue
        rows = np.asarray(scene["local_rows"], dtype=np.int64)
        cols = np.asarray(scene["local_cols"], dtype=np.int64)
        H = int(scene["H"])
        W = int(scene["W"])
        local_hard = hard_labels[s:e]

        n_rows = (H + block_size - 1) // block_size
        n_cols = (W + block_size - 1) // block_size
        n_tiles = n_rows * n_cols
        tile_group = rng_group.integers(0, n_folds, size=n_tiles)
        tile_idx = (rows // block_size) * n_cols + (cols // block_size)
        pix_group = tile_group[tile_idx]

        test_mask = pix_group == fold
        trainval_mask = ~test_mask

        tile_is_val = np.zeros(n_tiles, dtype=bool)
        tv_tiles = np.where(tile_group != fold)[0]
        if val_ratio > 0 and len(tv_tiles) > 0:
            u = rng_val.random(len(tv_tiles))
            tile_is_val[tv_tiles[u < float(val_ratio)]] = True
        val_mask = trainval_mask & tile_is_val[tile_idx]
        train_mask = trainval_mask & ~tile_is_val[tile_idx]

        if buffer > 0 and train_mask.any() and (val_mask.any() or test_mask.any()):
            train_img = np.zeros((H, W), dtype=bool)
            train_img[rows[train_mask], cols[train_mask]] = True
            forbidden = maximum_filter(train_img, size=2 * int(buffer) + 1)
            in_forbidden = forbidden[rows, cols]
            val_mask &= ~in_forbidden
            test_mask &= ~in_forbidden

        train_local = np.where(train_mask)[0]
        val_local = np.where(val_mask)[0]
        test_local = np.where(test_mask)[0]

        if match_train_distribution and len(train_local) > 0:
            train_counts = np.bincount(
                local_hard[train_local], minlength=num_classes
            ).astype(np.float64)
            train_total = train_counts.sum()
            if train_total > 0:
                train_props = train_counts / train_total

                def _resample(local_idx: np.ndarray) -> np.ndarray:
                    if len(local_idx) == 0:
                        return local_idx
                    cls = local_hard[local_idx]
                    avail = np.bincount(cls, minlength=num_classes)
                    scale = float(len(local_idx))
                    for c in range(num_classes):
                        if train_props[c] > 0:
                            scale = min(scale, avail[c] / train_props[c])
                    if scale <= 0:
                        return np.array([], dtype=np.int64)
                    out: List[np.ndarray] = []
                    for c in range(num_classes):
                        if train_props[c] <= 0:
                            continue
                        n_take = int(round(train_props[c] * scale))
                        n_take = min(n_take, int(avail[c]))
                        if n_take <= 0:
                            continue
                        c_idx = local_idx[cls == c]
                        chosen = rng_val.choice(c_idx, size=n_take, replace=False)
                        out.append(chosen)
                    if not out:
                        return np.array([], dtype=np.int64)
                    return np.concatenate(out)

                val_local = _resample(val_local)
                test_local = _resample(test_local)

        if len(train_local):
            train_global.append(s + train_local)
        if len(val_local):
            val_global.append(s + val_local)
        if len(test_local):
            test_global.append(s + test_local)

    def _cat(parts: List[np.ndarray]) -> np.ndarray:
        if not parts:
            return np.array([], dtype=np.int64)
        return np.concatenate(parts).astype(np.int64)

    return _cat(train_global), _cat(val_global), _cat(test_global)


def _load_soft_labels(path: Path) -> np.ndarray:
    """Load a 3-D ``(H, W, C)`` soft-label array as ``float32``."""
    arr = np.load(str(path))
    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3-D soft-label array (H, W, C) in {path}, "
            f"got shape {arr.shape}"
        )
    return arr.astype(np.float32)


def _list_label_files(folder: Path) -> List[Path]:
    """Return all ``.npy`` and ``.csv`` files in ``folder`` sorted by name."""
    files = sorted(p for p in folder.iterdir() if p.suffix in (".npy", ".csv"))
    if not files:
        raise FileNotFoundError(f"No .npy or .csv label files found in: {folder}")
    return files


def _load_label_file(path: Path) -> np.ndarray:
    """Load a label file as a 3-D ``(H, W, C)`` float32 array, converting CSV hard labels to one-hot."""
    if path.suffix == ".csv":
        hard = np.genfromtxt(str(path), delimiter=",", dtype=np.int64)
        if hard.ndim != 2:
            raise ValueError(
                f"Expected a 2-D integer label map (H, W) in {path}, "
                f"got shape {hard.shape}"
            )
        num_classes = int(hard[hard >= 0].max()) + 1 if (hard >= 0).any() else 1
        H, W = hard.shape
        soft = np.zeros((H, W, num_classes), dtype=np.float32)
        valid_rows, valid_cols = np.where(hard >= 0)
        soft[valid_rows, valid_cols, hard[valid_rows, valid_cols]] = 1.0
        return soft
    return _load_soft_labels(path)


_HYPSO_CUBE_SUFFIX = "_l1d_cube"
_HYPSO_LABEL_SUFFIX = "_labels"


def _hypso_key(stem: str, suffix: str) -> str:
    """Return the shared identifier of a Hypso file by stripping the cube/label suffix."""
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def _pair_hypso_cubes_with_labels(
    cube_files: List[Path], label_files: List[Path]
) -> List[Tuple[Path, Path]]:
    """Pair Hypso cubes with their matching label files by shared filename stem."""
    label_by_key = {
        _hypso_key(p.stem, _HYPSO_LABEL_SUFFIX): p for p in label_files
    }
    pairs: List[Tuple[Path, Path]] = []
    for cf in cube_files:
        key = _hypso_key(cf.stem, _HYPSO_CUBE_SUFFIX)
        lf = label_by_key.get(key)
        if lf is None:
            print(
                f"[SoftHypsoDataModule] WARNING: No label file found for cube "
                f"'{cf.name}' (expected '{key}{_HYPSO_LABEL_SUFFIX}.npy' or "
                f"'{key}{_HYPSO_LABEL_SUFFIX}.csv'); skipping this cube."
            )
            continue
        pairs.append((cf, lf))
    return pairs


def _bandwise_stats(flat: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return global per-band normalization stats (offset, scale) for ``mode``."""
    if mode == "standard":
        return flat.mean(axis=0, keepdims=True), flat.std(axis=0, keepdims=True)
    if mode == "robust":
        med = np.median(flat, axis=0, keepdims=True)
        q25 = np.percentile(flat, 25, axis=0, keepdims=True)
        q75 = np.percentile(flat, 75, axis=0, keepdims=True)
        return med, q75 - q25
    if mode == "minmax":
        return flat.min(axis=0, keepdims=True), flat.max(axis=0, keepdims=True) - flat.min(
            axis=0, keepdims=True
        )
    if mode == "percentile":
        p2 = np.percentile(flat, 2, axis=0, keepdims=True)
        p98 = np.percentile(flat, 98, axis=0, keepdims=True)
        return p2, p98 - p2
    if mode == "snv":
        return None, None

    raise ValueError(f"Unknown normalization mode: {mode}")


def _apply_bandwise_normalization(
    cube: np.ndarray, mode: str, offset: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Apply pre-computed per-band normalization stats to one cube."""
    out = (cube.astype(np.float32) - offset) / (scale + 1e-8)
    if mode == "percentile":
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def _cfg_nonneg_float(cfg: dict, name: str, default: float = 0.0) -> float:
    """Read numeric augmentation value and clamp to ``>= 0``."""
    try:
        value = float(cfg.get(name, default))
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(value):
        return float(default)
    return max(0.0, value)


def _cfg_int(cfg: dict, name: str, default: int = 0) -> int:
    """Read integer augmentation value with fallback."""
    try:
        return int(cfg.get(name, default))
    except (TypeError, ValueError):
        return int(default)

def _smooth_random_curve(rng, n: int, sigma: float) -> np.ndarray:
    """Return a unit-std, spectrally-smooth random curve of length ``n``."""
    raw = rng.standard_normal(n).astype(np.float32)
    if sigma and sigma > 0:
        radius = max(1, int(round(3 * sigma)))
        xs = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-(xs ** 2) / (2.0 * sigma * sigma))
        k /= k.sum()
        raw = np.convolve(raw, k, mode="same")
    s = float(raw.std())
    if s > 1e-8:
        raw = raw / s
    return raw.astype(np.float32)


def snv_normalize_cube(cube: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply Standard Normal Variate (SNV) normalization per pixel."""
    cube = cube.astype(np.float32)
    mean = cube.mean(axis=-1, keepdims=True)
    std = cube.std(axis=-1, keepdims=True) + eps
    cube_snv = (cube - mean) / std
    return cube_snv

def leave_cubes_out_split(
    scenes: List[dict],
    hard_labels: np.ndarray,
    held_out_cubes: List[str],
    train_per_class: List[int],
    val_per_class: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    val_cubes: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split by reserving whole held-out cubes for test (and optionally whole cubes for val)."""
    held = [h for h in held_out_cubes if str(h).strip()]
    vheld = [v for v in (val_cubes or []) if str(v).strip()]
    in_parts: List[np.ndarray] = []
    val_scene_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []
    in_names: List[str] = []
    val_names: List[str] = []
    out_names: List[str] = []

    for scene in scenes:
        s = int(scene["sample_start"])
        e = int(scene["sample_end"])
        cube_id = str(scene.get("cube_id", scene["name"]))
        if any(h in cube_id for h in held):
            out_names.append(cube_id)
            if e > s:
                test_parts.append(np.arange(s, e, dtype=np.int64))
        elif any(v in cube_id for v in vheld):
            val_names.append(cube_id)
            if e > s:
                val_scene_parts.append(np.arange(s, e, dtype=np.int64))
        else:
            in_names.append(cube_id)
            if e > s:
                in_parts.append(np.arange(s, e, dtype=np.int64))

    if not in_parts:
        raise ValueError(
            "leave_cubes_out produced no in-distribution pixels for train/val."
        )
    in_idx = np.concatenate(in_parts).astype(np.int64)
    local_hard = hard_labels[in_idx]

    if val_scene_parts:
        tr_local, _, _ = stratified_split(
            local_hard,
            mode="per_class_count",
            train_per_class=train_per_class,
            val_per_class=0,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        tr = in_idx[tr_local]
        va = np.concatenate(val_scene_parts).astype(np.int64)
    else:
        tr_local, va_local, _ = stratified_split(
            local_hard,
            mode="per_class_count",
            train_per_class=train_per_class,
            val_per_class=val_per_class,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        tr = in_idx[tr_local]
        va = in_idx[va_local]
    te = (
        np.concatenate(test_parts).astype(np.int64)
        if test_parts
        else np.array([], dtype=np.int64)
    )
    print(
        "[SoftHypsoDataModule] leave_cubes_out split: "
        f"train cubes={in_names} val cubes={val_names or '(sampled from train)'} "
        f"test cubes={out_names}"
    )
    return tr, va, te


class SoftHSIPatchDataset(Dataset):
    """Yields ``(patch, soft_target)`` tensors, with soft float targets instead of integer class ids."""

    def __init__(
        self,
        padded_cube: np.ndarray,
        sample: _Sample,
        patch_size: int,
        augment: Optional[dict] = None,
        scene_ids: Optional[np.ndarray] = None,
    ) -> None:
        self.cube = padded_cube
        self.coords = sample.coords
        self.labels = sample.labels
        self.patch_size = patch_size
        self.augment = augment
        self.scene_ids = scene_ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        r, c = self.coords[i]
        ps = self.patch_size
        patch = self.cube[r : r + ps, c : c + ps, :].copy()
        if self.augment is not None:
            rng = np.random.default_rng(int(torch.initial_seed()) ^ int(i))
            if bool(self.augment.get("flip_h", False)) and rng.random() < 0.5:
                patch = np.flip(patch, axis=1).copy()
            if bool(self.augment.get("flip_v", False)) and rng.random() < 0.5:
                patch = np.flip(patch, axis=0).copy()
            if bool(self.augment.get("rot90", False)):
                patch = np.rot90(
                    patch, k=int(rng.integers(0, 4)), axes=(0, 1)
                ).copy()

            brightness_jitter = _cfg_nonneg_float(
                self.augment, "brightness_jitter", 0.0
            )
            if brightness_jitter > 0:
                patch *= 1.0 + rng.uniform(
                    -brightness_jitter, brightness_jitter
                )

            band_gain_jitter = _cfg_nonneg_float(
                self.augment, "band_gain_jitter", 0.0
            )
            if band_gain_jitter > 0:
                gains = 1.0 + rng.uniform(
                    -band_gain_jitter,
                    band_gain_jitter,
                    size=(1, 1, patch.shape[-1]),
                ).astype(np.float32)
                patch *= gains

            gaussian_noise_std = _cfg_nonneg_float(
                self.augment, "gaussian_noise_std", 0.0
            )
            if gaussian_noise_std > 0:
                patch += rng.normal(
                    0.0, gaussian_noise_std, size=patch.shape
                ).astype(np.float32)

            dropout_prob = min(
                1.0, _cfg_nonneg_float(self.augment, "band_dropout_prob", 0.0)
            )
            if dropout_prob > 0 and rng.random() < dropout_prob:
                if patch.shape[-1] > 0:
                    band_dropout_size = _cfg_int(
                        self.augment, "band_dropout_size", 5
                    )
                    band_dropout_size = max(
                        1, min(band_dropout_size, patch.shape[-1])
                    )
                    start = int(
                        rng.integers(0, patch.shape[-1] - band_dropout_size + 1)
                    )
                    patch[..., start : start + band_dropout_size] = 0.0

            offset_std = self.augment.get("scene_offset_std", None)
            gain_std = self.augment.get("scene_gain_std", None)
            if offset_std is not None and gain_std is not None:
                strength = _cfg_nonneg_float(self.augment, "scene_strength", 1.0)
                if strength > 0:
                    smooth = _cfg_nonneg_float(self.augment, "scene_band_smooth", 5.0)
                    B = patch.shape[-1]
                    off = _smooth_random_curve(rng, B, smooth) * offset_std * strength
                    gn = _smooth_random_curve(rng, B, smooth) * gain_std * strength
                    patch = patch * (1.0 + gn[None, None, :]) + off[None, None, :]
                    patch = patch.astype(np.float32)

        x = torch.from_numpy(np.ascontiguousarray(patch)).float()
        y = torch.from_numpy(np.ascontiguousarray(self.labels[i])).float()
        if self.scene_ids is not None:
            return x, y, int(self.scene_ids[i])
        return x, y


class _PerEpochStratifiedSampler(Sampler):
    """Yields a fresh bucket-stratified (class, optionally scene) sub-sample each epoch."""

    def __init__(
        self,
        hard_labels: np.ndarray,
        num_samples: int,
        num_classes: int,
        base_seed: int,
        scene_ids: Optional[np.ndarray] = None,
    ) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self._num_samples = int(num_samples)
        self._base_seed = int(base_seed)
        self._epoch = 0

        if scene_ids is None:
            by_bucket: List[np.ndarray] = [
                np.where(hard_labels == c)[0].astype(np.int64)
                for c in range(int(num_classes))
            ]
        else:
            if len(scene_ids) != len(hard_labels):
                raise ValueError("scene_ids and hard_labels must have same length.")
            pairs = np.stack([hard_labels, scene_ids.astype(np.int64)], axis=1)
            pair_to_idx: Dict[Tuple[int, int], List[int]] = {}
            for i, (c, s) in enumerate(pairs):
                pair_to_idx.setdefault((int(c), int(s)), []).append(i)
            by_bucket = [
                np.asarray(v, dtype=np.int64)
                for v in pair_to_idx.values()
                if len(v) > 0
            ]

        self._by_bucket = by_bucket
        self._nonempty = [i for i, idxs in enumerate(self._by_bucket) if len(idxs) > 0]
        if not self._nonempty:
            raise ValueError(
                "No training pixels available for stratified sampling."
            )

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch explicitly so the seed advances correctly."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self):
        rng = np.random.default_rng(self._base_seed + self._epoch)
        self._epoch += 1

        per_bucket = int(np.ceil(self._num_samples / len(self._nonempty)))
        chunks: List[np.ndarray] = []
        for b in self._nonempty:
            idxs = self._by_bucket[b]
            replace = len(idxs) < per_bucket
            picked = rng.choice(idxs, size=per_bucket, replace=replace)
            chunks.append(picked)

        all_idx = np.concatenate(chunks)
        rng.shuffle(all_idx)
        all_idx = all_idx[: self._num_samples]
        return iter(all_idx.tolist())


class _RandomSubsetSampler(Sampler):
    """Yields a fresh uniformly-random subset of indices each epoch."""

    def __init__(self, n_total: int, num_samples: int, base_seed: int) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self._n_total = int(n_total)
        self._num_samples = min(int(num_samples), self._n_total)
        self._base_seed = int(base_seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self):
        rng = np.random.default_rng(self._base_seed + self._epoch)
        self._epoch += 1
        idx = rng.choice(self._n_total, size=self._num_samples, replace=False)
        return iter(idx.tolist())


class SoftHypsoDataModule(pl.LightningDataModule):
    """Lightning DataModule for the soft-label Hypso-style dataset."""

    def __init__(self, data_cfg, seed: int = 42):
        super().__init__()
        self.cfg = data_cfg
        self.seed = seed

        self._train_sampler: Optional[_PerEpochStratifiedSampler] = None
        self._val_sampler: Optional[_RandomSubsetSampler] = None
        self._all_scene_ids: Optional[np.ndarray] = None
        self._train_scene_ids: Optional[np.ndarray] = None
        self.num_train_scenes: int = 0
        self._scene_aug_offset_std: Optional[np.ndarray] = None
        self._scene_aug_gain_std: Optional[np.ndarray] = None

        self.num_bands: Optional[int] = None
        self.num_classes: Optional[int] = None
        self._padded_cube: Optional[np.ndarray] = None
        self._all_coords: Optional[np.ndarray] = None
        self._all_labels: Optional[np.ndarray] = None
        self._all_soft_labels: Optional[np.ndarray] = None
        self._train_idx = None
        self._val_idx = None
        self._test_idx = None
        self._scenes: Optional[List[dict]] = None

    def prepare_data(self) -> None:
        for key in ("train_val_dir_cube", "train_val_dir_labels"):
            if not hasattr(self.cfg, key):
                raise KeyError(
                    f"SoftHypsoDataModule requires data.{key} in the config."
                )
            if not Path(getattr(self.cfg, key)).exists():
                raise FileNotFoundError(
                    f"Required folder missing: {getattr(self.cfg, key)}"
                )

    def setup(self, stage: Optional[str] = None) -> None:
        cube_dir = Path(self.cfg.train_val_dir_cube)
        label_dir = Path(self.cfg.train_val_dir_labels)

        cube_files = _list_npy(cube_dir)
        label_files = _list_label_files(label_dir)
        pairs = _pair_hypso_cubes_with_labels(cube_files, label_files)
        if not pairs:
            raise ValueError(
                f"No cube/label pairs could be matched between {cube_dir} "
                f"and {label_dir}. Hypso cubes are expected to be named "
                f"'<id>{_HYPSO_CUBE_SUFFIX}.npy' with matching labels named "
                f"'<id>{_HYPSO_LABEL_SUFFIX}.npy' or '<id>{_HYPSO_LABEL_SUFFIX}.csv'."
            )

        cubes = [_load_cube(cp) for cp, _ in pairs]
        labels = [_load_label_file(lp) for _, lp in pairs]

        drop_leading = int(getattr(self.cfg, "drop_leading_bands", 3))
        if drop_leading < 0:
            raise ValueError(
                f"drop_leading_bands must be >= 0, got {drop_leading}."
            )
        if drop_leading > 0:
            cubes = [c[..., drop_leading:] for c in cubes]

        bands = cubes[0].shape[-1]
        n_classes_total = labels[0].shape[-1]
        for i, (c, l) in enumerate(zip(cubes, labels)):
            if c.shape[-1] != bands:
                raise ValueError(
                    f"Cube {i} has {c.shape[-1]} bands but cube 0 has {bands}."
                )
            if c.shape[:2] != l.shape[:2]:
                raise ValueError(
                    f"Cube {i} spatial shape {c.shape[:2]} does not match "
                    f"label spatial shape {l.shape[:2]}."
                )
            if l.shape[-1] != n_classes_total:
                raise ValueError(
                    f"Label file {i} has {l.shape[-1]} classes but file 0 has "
                    f"{n_classes_total}."
                )
        self.num_bands = int(bands)

        ignore_last_n = int(getattr(self.cfg, "ignore_last_n_classes", 2))
        if ignore_last_n < 0 or ignore_last_n >= n_classes_total:
            raise ValueError(
                f"ignore_last_n_classes={ignore_last_n} is invalid for soft "
                f"labels with {n_classes_total} classes."
            )
        kept_classes = n_classes_total - ignore_last_n
        self.num_classes = int(kept_classes)
        mass_thr = float(getattr(self.cfg, "label_mass_threshold", 0.0))
        purity_thr = float(getattr(self.cfg, "purity_threshold", 0.0))
        if not 0.0 <= purity_thr <= 1.0:
            raise ValueError(
                f"purity_threshold must be in [0, 1], got {purity_thr}."
            )

        norm = str(getattr(self.cfg, "normalization", "standard"))
        if norm == "svn":
            norm = "snv"
        global_norm = bool(getattr(self.cfg, "global_normalization", False))
        if norm == "snv":
            cubes = [snv_normalize_cube(c) for c in cubes]
        elif global_norm:
            flat = np.concatenate(
                [c.reshape(-1, c.shape[-1]).astype(np.float32) for c in cubes],
                axis=0,
            )
            offset, scale = _bandwise_stats(flat, norm)
            cubes = [
                _apply_bandwise_normalization(c, norm, offset, scale)
                for c in cubes
            ]
        else:
            cubes = [normalize_cube(c, norm) for c in cubes]

        if getattr(self.cfg, "l2_normalize_spectrum", False):
            cubes = [l2_normalize_spectrum(c) for c in cubes]

        ps = int(self.cfg.patch_size)
        pad = ps // 2

        padded = [mirror_pad(c, pad) for c in cubes]
        max_w = max(p.shape[1] for p in padded)
        padded = [
            np.pad(
                p,
                ((0, 0), (0, max_w - p.shape[1]), (0, 0)),
                mode="constant",
            )
            if p.shape[1] != max_w
            else p
            for p in padded
        ]
        self._padded_cube = np.concatenate(padded, axis=0).astype(np.float32)

        all_coords: List[np.ndarray] = []
        all_soft: List[np.ndarray] = []
        all_hard: List[np.ndarray] = []
        scenes: List[dict] = []

        row_offset = 0
        running = 0
        for (cube_path, _label_path), cube, lab, padded_cube in zip(
            pairs, cubes, labels, padded
        ):
            kept = lab[..., :kept_classes]
            mass = kept.sum(axis=-1)
            valid = mass > mass_thr
            rows, cols = np.where(valid)

            if len(rows):
                soft = kept[rows, cols] / np.maximum(
                    mass[rows, cols, None], np.float32(1e-12)
                )
                if purity_thr > 0.0:
                    pure = soft.max(axis=-1) >= purity_thr
                    rows = rows[pure]
                    cols = cols[pure]
                    soft = soft[pure]
                hard = soft.argmax(axis=-1).astype(np.int64)

            if len(rows):
                _spec = cube[rows, cols]
                mean_spec = _spec.mean(axis=0).astype(np.float32)
                std_spec = _spec.std(axis=0).astype(np.float32)
            else:
                mean_spec = std_spec = None

            scene = {
                "name": Path(cube_path).stem,
                "cube_id": _hypso_key(Path(cube_path).stem, _HYPSO_CUBE_SUFFIX),
                "H": int(lab.shape[0]),
                "W": int(lab.shape[1]),
                "row_offset": int(row_offset),
                "local_rows": rows.astype(np.int64),
                "local_cols": cols.astype(np.int64),
                "sample_start": int(running),
                "sample_end": int(running + len(rows)),
                "mean_spec": mean_spec,
                "std_spec": std_spec,
            }
            scenes.append(scene)
            if len(rows):
                coords = np.stack([rows + row_offset, cols], axis=1)
                all_coords.append(coords)
                all_soft.append(soft.astype(np.float32))
                all_hard.append(hard)
                running += len(rows)
            row_offset += padded_cube.shape[0]

        if not all_coords:
            raise RuntimeError("No labelled pixels found in any of the cubes.")

        self._all_coords = np.concatenate(all_coords, axis=0)
        self._all_soft_labels = np.concatenate(all_soft, axis=0)
        self._all_labels = np.concatenate(all_hard, axis=0)
        self._scenes = scenes

        sid_chunks = [
            np.full(s["sample_end"] - s["sample_start"], i, dtype=np.int64)
            for i, s in enumerate(scenes)
            if s["sample_end"] > s["sample_start"]
        ]
        self._all_scene_ids = (
            np.concatenate(sid_chunks) if sid_chunks else np.array([], dtype=np.int64)
        )

        split_mode = str(self.cfg.split.mode)
        if split_mode == "spatial_disjoint":
            spatial_cfg = getattr(self.cfg.split, "spatial", None)
            if spatial_cfg is None:
                raise KeyError(
                    "split.mode='spatial_disjoint' requires a 'split.spatial' "
                    "sub-block in the config (block_size, train_ratio, "
                    "val_ratio, test_ratio, ...)."
                )
            block_size = int(getattr(spatial_cfg, "block_size", max(2 * ps, 16)))
            sp_train = float(getattr(spatial_cfg, "train_ratio", 0.6))
            sp_val = float(getattr(spatial_cfg, "val_ratio", 0.2))
            sp_test = float(getattr(spatial_cfg, "test_ratio", 0.2))
            buf_cfg = getattr(spatial_cfg, "buffer", None)
            buffer = ps - 1 if buf_cfg is None else int(buf_cfg)
            match_dist = bool(
                getattr(spatial_cfg, "match_train_distribution", True)
            )
            tr, va, te = spatial_disjoint_split(
                scenes=self._scenes,
                hard_labels=self._all_labels,
                num_classes=int(self.num_classes),
                block_size=block_size,
                train_ratio=sp_train,
                val_ratio=sp_val,
                test_ratio=sp_test,
                buffer=buffer,
                match_train_distribution=match_dist,
                seed=self.seed,
            )
            print(
                f"[SoftHypsoDataModule] spatial_disjoint split: "
                f"block_size={block_size} buffer={buffer} "
                f"ratios=({sp_train},{sp_val},{sp_test}) "
                f"match_train_distribution={match_dist}"
            )
        elif split_mode == "leave_cubes_out":
            held_out = getattr(self.cfg.split, "held_out_cubes", [])
            val_cubes = getattr(self.cfg.split, "val_cubes", []) or []
            tr, va, te = leave_cubes_out_split(
                scenes=self._scenes,
                hard_labels=self._all_labels,
                held_out_cubes=held_out,
                train_per_class=self.cfg.split.train_per_class,
                val_per_class=int(self.cfg.split.val_per_class),
                train_ratio=float(self.cfg.split.train_ratio),
                val_ratio=float(self.cfg.split.val_ratio),
                seed=self.seed,
                val_cubes=list(val_cubes),
            )
        else:
            tr, va, te = stratified_split(
                self._all_labels,
                mode=split_mode,
                train_per_class=self.cfg.split.train_per_class,
                val_per_class=int(self.cfg.split.val_per_class),
                train_ratio=float(self.cfg.split.train_ratio),
                val_ratio=float(self.cfg.split.val_ratio),
                seed=self.seed,
            )
        self._train_idx, self._val_idx, self._test_idx = tr, va, te

        self.num_train_scenes = 0
        self._train_scene_ids = None
        if self._all_scene_ids is not None and len(self._all_scene_ids) and len(tr):
            train_sids = self._all_scene_ids[tr]
            uniq = np.unique(train_sids)
            remap = {int(orig): new for new, orig in enumerate(uniq)}
            self._train_scene_ids = np.array(
                [remap[int(s)] for s in train_sids], dtype=np.int64
            )
            self.num_train_scenes = int(len(uniq))
            print(
                f"[SoftHypsoDataModule] remapped {self.num_train_scenes} training "
                f"scene ids to contiguous 0..{self.num_train_scenes - 1}."
            )

            train_means = [
                self._scenes[i]["mean_spec"]
                for i in uniq
                if self._scenes[i].get("mean_spec") is not None
            ]
            train_stds = [
                self._scenes[i]["std_spec"]
                for i in uniq
                if self._scenes[i].get("std_spec") is not None
            ]
            if len(train_means) >= 2:
                self._scene_aug_offset_std = np.std(
                    np.stack(train_means, axis=0), axis=0
                ).astype(np.float32)
                self._scene_aug_gain_std = np.std(
                    np.stack(train_stds, axis=0), axis=0
                ).astype(np.float32)
                print(
                    "[SoftHypsoDataModule] scene-radiometric aug stats: "
                    f"mean band-offset std={float(self._scene_aug_offset_std.mean()):.4f}, "
                    f"mean band-gain std={float(self._scene_aug_gain_std.mean()):.4f} "
                    f"(over {len(train_means)} training scenes)."
                )

        print(
            f"[SoftHypsoDataModule] bands={self.num_bands} "
            f"classes={self.num_classes} (ignored last {ignore_last_n}) "
            f"purity_threshold={purity_thr} "
            f"train={len(self._train_idx)} val={len(self._val_idx)} "
            f"test={len(self._test_idx)} virtual_cube={self._padded_cube.shape}"
        )

    def _make_loader(
        self,
        idx: np.ndarray,
        shuffle: bool,
        sampler: Optional[Sampler] = None,
        augment: Optional[dict] = None,
        scene_ids: Optional[np.ndarray] = None,
    ) -> DataLoader:
        sample = _Sample(
            coords=self._all_coords[idx],
            labels=self._all_soft_labels[idx],
        )
        ds = SoftHSIPatchDataset(
            self._padded_cube,
            sample,
            int(self.cfg.patch_size),
            augment=augment,
            scene_ids=scene_ids,
        )
        return DataLoader(
            ds,
            batch_size=int(self.cfg.batch_size),
            shuffle=False if sampler is not None else shuffle,
            sampler=sampler,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
            drop_last=False,
            persistent_workers=int(self.cfg.num_workers) > 0,
        )

    def train_dataloader(self) -> DataLoader:
        aug_cfg = getattr(self.cfg, "augment", None)
        train_augment = None
        if aug_cfg is not None:
            train_augment = {
                "flip_h": bool(getattr(aug_cfg, "flip_h", False)),
                "flip_v": bool(getattr(aug_cfg, "flip_v", False)),
                "rot90": bool(getattr(aug_cfg, "rot90", False)),
                "brightness_jitter": float(
                    getattr(aug_cfg, "brightness_jitter", 0.0)
                ),
                "band_gain_jitter": float(
                    getattr(aug_cfg, "band_gain_jitter", 0.0)
                ),
                "gaussian_noise_std": float(
                    getattr(aug_cfg, "gaussian_noise_std", 0.0)
                ),
                "band_dropout_prob": float(
                    getattr(aug_cfg, "band_dropout_prob", 0.0)
                ),
                "band_dropout_size": int(
                    getattr(aug_cfg, "band_dropout_size", 5)
                ),
            }
            sr_cfg = getattr(aug_cfg, "scene_radiometric", None)
            if (
                sr_cfg is not None
                and bool(getattr(sr_cfg, "enabled", False))
                and self._scene_aug_offset_std is not None
                and self._scene_aug_gain_std is not None
            ):
                train_augment["scene_offset_std"] = self._scene_aug_offset_std
                train_augment["scene_gain_std"] = self._scene_aug_gain_std
                train_augment["scene_strength"] = float(
                    getattr(sr_cfg, "strength", 1.0)
                )
                train_augment["scene_band_smooth"] = float(
                    getattr(sr_cfg, "band_smooth_sigma", 5.0)
                )
                print(
                    "[SoftHypsoDataModule] scene-radiometric augmentation ON "
                    f"(strength={train_augment['scene_strength']}, "
                    f"band_smooth={train_augment['scene_band_smooth']})."
                )

        train_n_batches = getattr(self.cfg, "train_n_batches", None)
        batch_size = int(self.cfg.batch_size)
        train_size = len(self._train_idx)
        total_batches = (train_size + batch_size - 1) // batch_size

        _scene_ids_all = self._train_scene_ids
        if (
            train_n_batches is None
            or int(train_n_batches) <= 0
            or int(train_n_batches) >= total_batches
        ):
            return self._make_loader(
                self._train_idx, shuffle=True, augment=train_augment,
                scene_ids=_scene_ids_all,
            )

        n_batches = int(train_n_batches)
        num_samples = n_batches * batch_size
        hard_train = self._all_labels[self._train_idx]
        scene_ids = None
        if bool(getattr(self.cfg, "scene_balanced_sampler", False)):
            if self._scenes is None:
                raise RuntimeError("Scene metadata unavailable for scene balancing.")
            scene_by_sample = np.empty(len(self._all_labels), dtype=np.int64)
            for scene_i, scene in enumerate(self._scenes):
                s = int(scene["sample_start"])
                e = int(scene["sample_end"])
                scene_by_sample[s:e] = scene_i
            scene_ids = scene_by_sample[self._train_idx]
        sampler = _PerEpochStratifiedSampler(
            hard_labels=hard_train,
            num_samples=num_samples,
            num_classes=int(self.num_classes),
            base_seed=int(self.seed),
            scene_ids=scene_ids,
        )
        self._train_sampler = sampler
        print(
            f"[SoftHypsoDataModule] Sub-sampled training: {n_batches} batches "
            f"× {batch_size} = {num_samples} pixels/epoch (of {train_size} "
            f"available), class-stratified, fresh resample each epoch."
        )
        return self._make_loader(
            self._train_idx,
            shuffle=False,
            sampler=sampler,
            augment=train_augment,
            scene_ids=self._train_scene_ids,
        )

    def val_dataloader(self) -> DataLoader:
        val_n_batches = getattr(self.cfg, "val_n_batches", None)
        batch_size = int(self.cfg.batch_size)
        val_size = len(self._val_idx)
        total_batches = (val_size + batch_size - 1) // batch_size

        if (
            val_n_batches is None
            or int(val_n_batches) <= 0
            or int(val_n_batches) >= total_batches
        ):
            return self._make_loader(self._val_idx, shuffle=False, augment=None)

        n_batches = int(val_n_batches)
        num_samples = n_batches * batch_size
        sampler = _RandomSubsetSampler(
            n_total=val_size,
            num_samples=num_samples,
            base_seed=int(self.seed) + 1,
        )
        self._val_sampler = sampler
        print(
            f"[SoftHypsoDataModule] Sub-sampled validation: {n_batches} batches "
            f"× {batch_size} = {num_samples} pixels/epoch (of {val_size} available), "
            f"fresh resample each epoch."
        )
        return self._make_loader(
            self._val_idx,
            shuffle=False,
            sampler=sampler,
            augment=None,
        )

    def test_dataloader(self) -> DataLoader:
        return self._make_loader(self._test_idx, shuffle=False, augment=None)

    def full_image_loader(self, batch_size: Optional[int] = None) -> DataLoader:
        ps = int(self.cfg.patch_size)
        H = self._padded_cube.shape[0] - (ps // 2) * 2
        W = self._padded_cube.shape[1] - (ps // 2) * 2
        rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        coords = np.stack([rows.ravel(), cols.ravel()], axis=1)
        labels = np.zeros(
            (len(coords), int(self.num_classes)), dtype=np.float32
        )
        sample = _Sample(coords=coords, labels=labels)
        ds = SoftHSIPatchDataset(self._padded_cube, sample, ps)
        return DataLoader(
            ds,
            batch_size=batch_size or int(self.cfg.batch_size),
            shuffle=False,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )
