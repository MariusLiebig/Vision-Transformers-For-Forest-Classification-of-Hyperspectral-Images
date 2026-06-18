"""Indian Pines dataset and LightningDataModule for loading, normalizing, and patch-extracting the hyperspectral cube."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


def load_mat(path: str, key: str) -> np.ndarray:
    """Load a numpy array from a MATLAB ``.mat`` file under ``key``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Could not find data file: {p}")
    mat = loadmat(str(p))
    if key not in mat:
        raise KeyError(
            f"Key '{key}' not found in {p}. Available keys: "
            f"{[k for k in mat.keys() if not k.startswith('__')]}"
        )
    return np.asarray(mat[key])


def normalize_cube(cube: np.ndarray, mode: str = "standard") -> np.ndarray:
    """Per-band normalization of a ``(H, W, B)`` cube using one of several modes."""
    cube = cube.astype(np.float32)
    H, W, B = cube.shape
    flat = cube.reshape(-1, B)
    if mode == "standard":
        mean = flat.mean(axis=0, keepdims=True)
        std = flat.std(axis=0, keepdims=True) + 1e-8
        flat = (flat - mean) / std
    elif mode == "minmax":
        mn = flat.min(axis=0, keepdims=True)
        mx = flat.max(axis=0, keepdims=True)
        flat = (flat - mn) / (mx - mn + 1e-8)
    elif mode == "robust":
        med = np.median(flat, axis=0, keepdims=True)
        q25 = np.percentile(flat, 25, axis=0, keepdims=True)
        q75 = np.percentile(flat, 75, axis=0, keepdims=True)
        iqr = q75 - q25
        flat = (flat - med) / (iqr + 1e-8)
    elif mode == "percentile":
        p2 = np.percentile(flat, 2, axis=0, keepdims=True)
        p98 = np.percentile(flat, 98, axis=0, keepdims=True)
        flat = (flat - p2) / (p98 - p2 + 1e-8)
        flat = np.clip(flat, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
    return flat.reshape(H, W, B)


def l2_normalize_spectrum(cube: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize each pixel spectrum of a ``(H, W, B)`` cube."""
    cube = cube.astype(np.float32)
    norms = np.linalg.norm(cube, axis=-1, keepdims=True)
    return cube / np.maximum(norms, np.float32(eps))


def mirror_pad(cube: np.ndarray, pad: int) -> np.ndarray:
    """Mirror-pad the spatial dims of a (H, W, B) cube by ``pad`` on each side."""
    if pad <= 0:
        return cube
    return np.pad(cube, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")


def stratified_split(
    labels: np.ndarray,
    mode: str,
    train_per_class: list[int],
    val_per_class: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) into ``labels``."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    train_idx, val_idx, test_idx = [], [], []

    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        if mode == "per_class_count":
            n_tr = min(train_per_class[int(c)], max(1, n - 2))
            print(f"Class {c}: {n} samples, {n_tr} train, ", end="")
            n_val = min(val_per_class, max(1, n - n_tr - 1))
        elif mode == "percentage":
            n_tr = max(1, int(round(train_ratio * n)))
            n_val = max(1, int(round(val_ratio * n)))
            if n_tr + n_val >= n:
                n_tr = max(1, n - 2)
                n_val = 1
        else:
            raise ValueError(f"Unknown split mode: {mode}")
        train_idx.extend(idx[:n_tr].tolist())
        val_idx.extend(idx[n_tr : n_tr + n_val].tolist())
        test_idx.extend(idx[n_tr + n_val :].tolist())
        print(f"Class {c}: {n} samples, {n_tr} train, {n_val} val, {n - n_tr - n_val} test")

    return (
        np.array(train_idx, dtype=np.int64),
        np.array(val_idx, dtype=np.int64),
        np.array(test_idx, dtype=np.int64),
    )


@dataclass
class _Sample:
    coords: np.ndarray
    labels: np.ndarray


class HSIPatchDataset(Dataset):
    """Yields ``(patch, label)`` tensors."""

    def __init__(self, padded_cube: np.ndarray, sample: _Sample, patch_size: int):
        self.cube = padded_cube
        self.coords = sample.coords
        self.labels = sample.labels
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        r, c = self.coords[i]
        ps = self.patch_size
        patch = self.cube[r : r + ps, c : c + ps, :]
        x = torch.from_numpy(np.ascontiguousarray(patch)).float()
        y = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return x, y


class IndianPinesDataModule(pl.LightningDataModule):
    """Lightning DataModule for the Indian Pines dataset."""

    def __init__(self, data_cfg, seed: int = 42):
        super().__init__()
        self.cfg = data_cfg
        self.seed = seed

        self.num_bands: Optional[int] = None
        self.num_classes: Optional[int] = None
        self._padded_cube: Optional[np.ndarray] = None
        self._all_coords: Optional[np.ndarray] = None
        self._all_labels: Optional[np.ndarray] = None
        self._train_idx = None
        self._val_idx = None
        self._test_idx = None

    def prepare_data(self) -> None:  # noqa: D401
        for p in (self.cfg.image_path, self.cfg.gt_path):
            if not Path(p).exists():
                raise FileNotFoundError(f"Required file missing: {p}")

    def setup(self, stage: Optional[str] = None) -> None:
        cube = load_mat(self.cfg.image_path, self.cfg.image_key)
        gt = load_mat(self.cfg.gt_path, self.cfg.gt_key).astype(np.int64)

        cube = normalize_cube(cube, self.cfg.normalization)
        ps = int(self.cfg.patch_size)
        pad = ps // 2
        self._padded_cube = mirror_pad(cube, pad)
        self.num_bands = cube.shape[-1]

        rows, cols = np.where(gt > 0)
        labels = gt[rows, cols] - 1
        self.num_classes = int(labels.max() + 1)

        coords = np.stack([rows, cols], axis=1)

        self._all_coords = coords
        self._all_labels = labels

        if str(self.cfg.split.mode) == "tr_te_mat":
            tr, va, te = self._split_from_tr_te_mat(coords)
        else:
            tr, va, te = stratified_split(
                labels,
                mode=self.cfg.split.mode,
                train_per_class=self.cfg.split.train_per_class,
                val_per_class=int(self.cfg.split.val_per_class),
                train_ratio=float(self.cfg.split.train_ratio),
                val_ratio=float(self.cfg.split.val_ratio),
                seed=self.seed,
            )
        self._train_idx, self._val_idx, self._test_idx = tr, va, te

    def _split_from_tr_te_mat(
        self, coords: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load a fixed train/test split from a .mat file with TR and TE masks."""
        path = str(self.cfg.split.tr_te_path)
        tr_key = str(getattr(self.cfg.split, "tr_key", "TR"))
        te_key = str(getattr(self.cfg.split, "te_key", "TE"))
        TR = load_mat(path, tr_key)
        TE = load_mat(path, te_key)

        tr_rc = set(zip(*np.where(TR > 0)))
        te_rc = set(zip(*np.where(TE > 0)))

        train_idx, test_idx = [], []
        for i, (r, c) in enumerate(coords):
            if (r, c) in tr_rc:
                train_idx.append(i)
            elif (r, c) in te_rc:
                test_idx.append(i)

        train_idx = np.array(train_idx, dtype=np.int64)
        test_idx = np.array(test_idx, dtype=np.int64)

        val_ratio = float(getattr(self.cfg.split, "val_ratio", 0.0))
        if val_ratio > 0.0:
            tr_labels = self._all_labels[train_idx]
            rng = np.random.default_rng(self.seed)
            keep, val = [], []
            for cls in np.unique(tr_labels):
                cls_idx = train_idx[tr_labels == cls]
                rng.shuffle(cls_idx)
                n_val = max(1, int(round(len(cls_idx) * val_ratio)))
                n_val = min(n_val, len(cls_idx) - 1)
                val.extend(cls_idx[:n_val].tolist())
                keep.extend(cls_idx[n_val:].tolist())
            train_idx = np.array(keep, dtype=np.int64)
            val_idx = np.array(val, dtype=np.int64)
        else:
            val_idx = np.array([], dtype=np.int64)

        print(f"[tr_te_mat] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
        return train_idx, val_idx, test_idx

    def _make_loader(self, idx: np.ndarray, shuffle: bool) -> DataLoader:
        sample = _Sample(coords=self._all_coords[idx], labels=self._all_labels[idx])
        ds = HSIPatchDataset(self._padded_cube, sample, int(self.cfg.patch_size))
        return DataLoader(
            ds,
            batch_size=int(self.cfg.batch_size),
            shuffle=shuffle,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
            drop_last=False,
            persistent_workers=int(self.cfg.num_workers) > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._make_loader(self._train_idx, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        if len(self._val_idx) == 0:
            return DataLoader([], batch_size=1)
        return self._make_loader(self._val_idx, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._make_loader(self._test_idx, shuffle=False)

    def full_image_loader(self, batch_size: Optional[int] = None) -> DataLoader:
        H = self._padded_cube.shape[0] - (int(self.cfg.patch_size) // 2) * 2
        W = self._padded_cube.shape[1] - (int(self.cfg.patch_size) // 2) * 2
        rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        coords = np.stack([rows.ravel(), cols.ravel()], axis=1)
        labels = np.zeros(len(coords), dtype=np.int64)
        sample = _Sample(coords=coords, labels=labels)
        ds = HSIPatchDataset(self._padded_cube, sample, int(self.cfg.patch_size))
        return DataLoader(
            ds,
            batch_size=batch_size or int(self.cfg.batch_size),
            shuffle=False,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )
