"""Drone hyperspectral dataset and LightningDataModule."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Sampler

from src.data.indian_pines import (
    HSIPatchDataset,
    _Sample,
    mirror_pad,
    normalize_cube,
    stratified_split,
)


def _list_npy(folder: Path) -> List[Path]:
    """Return all ``.npy`` files in ``folder`` sorted by name."""
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix == ".npy")
    if not files:
        raise FileNotFoundError(f"No .npy files found in: {folder}")
    return files


def _load_cube(path: Path) -> np.ndarray:
    """Load a hyperspectral cube and return it as ``(H, W, B)``."""
    arr = np.load(str(path))
    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3-D cube (H, W, B) in {path}, got shape {arr.shape}"
        )
    return np.ascontiguousarray(arr)


def _crop_bands_to_range(
    cubes: List[np.ndarray], crop_cfg
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Keep only spectral bands whose wavelength lies within a range."""
    wl_path = Path(str(getattr(crop_cfg, "wavelengths_file", "wavelengths.npy")))
    wl = np.load(str(wl_path)).astype(float).ravel()
    nb = int(cubes[0].shape[-1])
    if wl.shape[0] != nb:
        raise ValueError(
            f"spectral_crop: wavelengths file '{wl_path}' has {wl.shape[0]} "
            f"entries but cubes have {nb} bands."
        )
    lo = float(getattr(crop_cfg, "min_nm", 400.0))
    hi = float(getattr(crop_cfg, "max_nm", 800.0))
    mask = (wl >= lo) & (wl <= hi)
    keep = int(mask.sum())
    if keep == 0:
        raise ValueError(
            f"spectral_crop: no bands fall in [{lo}, {hi}] nm "
            f"(available {wl.min():.1f}-{wl.max():.1f} nm)."
        )
    print(
        f"[DroneDataModule] spectral_crop: keeping {keep}/{nb} bands in "
        f"[{lo}, {hi}] nm ({wl[mask].min():.1f}-{wl[mask].max():.1f} nm)",
        flush=True,
    )
    return [np.ascontiguousarray(c[:, :, mask]) for c in cubes], mask


def _load_labels(path: Path) -> np.ndarray:
    """Load a 2-D ground-truth label array."""
    arr = np.load(str(path))
    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2-D label array (H, W) in {path}, got shape {arr.shape}"
        )
    return arr.astype(np.int64)


def _pair_cubes_with_labels(
    cube_files: List[Path], label_files: List[Path]
) -> List[Tuple[Path, Path]]:
    """Pair cubes with their matching label files."""
    def _norm(stem: str) -> str:
        s = stem.lower()
        for tok in (
            "labels", "label", "cube", "cubes", "gt", "mask", "image", "img"
        ):
            if s.startswith(tok):
                s = s[len(tok):]
            if s.endswith(tok):
                s = s[: -len(tok)]
        return s.strip("_- ")

    label_by_norm = {_norm(p.stem): p for p in label_files}
    pairs: List[Tuple[Path, Path]] = []
    used: set[Path] = set()
    for cf in cube_files:
        key = _norm(cf.stem)
        lf = label_by_norm.get(key)
        if lf is not None and lf not in used:
            pairs.append((cf, lf))
            used.add(lf)

    if not pairs:
        if len(cube_files) != len(label_files):
            raise ValueError(
                "Could not pair cubes with labels: "
                f"{len(cube_files)} cubes vs {len(label_files)} label files."
            )
        pairs = list(zip(cube_files, label_files))
    return pairs


class DroneDataModule(pl.LightningDataModule):
    """Lightning DataModule for the Drone hyperspectral dataset."""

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
        self._scenes: Optional[List[dict]] = None

    def prepare_data(self) -> None:  # noqa: D401
        for key in ("train_val_dir_cube", "train_val_dir_labels"):
            if not hasattr(self.cfg, key):
                raise KeyError(
                    f"DroneDataModule requires data.{key} in the config."
                )
            if not Path(getattr(self.cfg, key)).exists():
                raise FileNotFoundError(
                    f"Required folder missing: {getattr(self.cfg, key)}"
                )

    def setup(self, stage: Optional[str] = None) -> None:
        cube_dir = Path(self.cfg.train_val_dir_cube)
        label_dir = Path(self.cfg.train_val_dir_labels)

        cube_files = _list_npy(cube_dir)
        label_files = _list_npy(label_dir)
        if len(cube_files) == 0 or len(label_files) == 0:
            raise ValueError(
                "Expected at least one cube and one label file under "
                f"{cube_dir} / {label_dir}, "
                f"found {len(cube_files)} cubes and {len(label_files)} labels."
            )
        pairs = _pair_cubes_with_labels(cube_files, label_files)
        if not pairs:
            raise ValueError(
                f"No cube/label pairs could be matched between {cube_dir} "
                f"and {label_dir}."
            )

        cubes = [_load_cube(cp) for cp, _ in pairs]
        labels = [_load_labels(lp) for _, lp in pairs]

        crop_cfg = getattr(self.cfg, "spectral_crop", None)
        if crop_cfg is not None and bool(getattr(crop_cfg, "enabled", False)):
            cubes, _ = _crop_bands_to_range(cubes, crop_cfg)

        bands = cubes[0].shape[-1]
        for i, (c, l) in enumerate(zip(cubes, labels)):
            if c.shape[-1] != bands:
                raise ValueError(
                    f"Cube {i} has {c.shape[-1]} bands but cube 0 has {bands}."
                )
            if c.shape[:2] != l.shape:
                raise ValueError(
                    f"Cube {i} spatial shape {c.shape[:2]} does not match "
                    f"label shape {l.shape}."
                )
        self.num_bands = int(bands)

        norm = str(getattr(self.cfg, "normalization", "standard"))
        cubes = [normalize_cube(c, norm) for c in cubes]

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

        ignore_label = int(getattr(self.cfg, "ignore_label", 0))
        all_coords: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        scenes: List[dict] = []

        row_offset = 0
        running = 0
        for (cube_path, _label_path), cube, lab, padded_cube in zip(
            pairs, cubes, labels, padded
        ):
            rows, cols = np.where(lab != ignore_label)
            scene = {
                "name": Path(cube_path).stem,
                "H": int(lab.shape[0]),
                "W": int(lab.shape[1]),
                "row_offset": int(row_offset),
                "local_rows": rows.astype(np.int64),
                "local_cols": cols.astype(np.int64),
                "sample_start": int(running),
                "sample_end": int(running + len(rows)),
            }
            scenes.append(scene)
            if len(rows) == 0:
                row_offset += padded_cube.shape[0]
                continue
            sample_labels = lab[rows, cols]
            coords = np.stack([rows + row_offset, cols], axis=1)
            all_coords.append(coords)
            all_labels.append(sample_labels)
            running += len(rows)
            row_offset += padded_cube.shape[0]

        if not all_coords:
            raise RuntimeError("No labelled pixels found in any of the cubes.")

        self._all_coords = np.concatenate(all_coords, axis=0)
        raw_labels = np.concatenate(all_labels, axis=0)

        unique_labels = np.unique(raw_labels)
        remap = {int(v): i for i, v in enumerate(unique_labels)}
        self._all_labels = np.array(
            [remap[int(v)] for v in raw_labels], dtype=np.int64
        )
        self.num_classes = int(len(unique_labels))
        self._scenes = scenes

        split_mode = str(self.cfg.split.mode)
        if split_mode == "spatial_disjoint":
            from src.data.soft_hypso import spatial_disjoint_split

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
                f"[DroneDataModule] spatial_disjoint split: "
                f"block_size={block_size} buffer={buffer} "
                f"ratios=({sp_train},{sp_val},{sp_test}) "
                f"match_train_distribution={match_dist}"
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

        print(
            f"[DroneDataModule] bands={self.num_bands} classes={self.num_classes} "
            f"train={len(self._train_idx)} val={len(self._val_idx)} "
            f"test={len(self._test_idx)} "
            f"virtual_cube={self._padded_cube.shape}"
        )

    def _make_loader(
        self,
        idx: np.ndarray,
        shuffle: bool,
        sampler: Optional[Sampler] = None,
    ) -> DataLoader:
        sample = _Sample(coords=self._all_coords[idx], labels=self._all_labels[idx])
        ds = HSIPatchDataset(self._padded_cube, sample, int(self.cfg.patch_size))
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
        train_n_batches = getattr(self.cfg, "train_n_batches", None)
        batch_size = int(self.cfg.batch_size)
        train_size = len(self._train_idx)
        total_batches = (train_size + batch_size - 1) // batch_size

        if (
            train_n_batches is None
            or int(train_n_batches) <= 0
            or int(train_n_batches) >= total_batches
        ):
            return self._make_loader(self._train_idx, shuffle=True)

        from src.data.soft_hypso import _PerEpochStratifiedSampler

        n_batches = int(train_n_batches)
        num_samples = n_batches * batch_size
        hard_train = self._all_labels[self._train_idx]
        sampler = _PerEpochStratifiedSampler(
            hard_labels=hard_train,
            num_samples=num_samples,
            num_classes=int(self.num_classes),
            base_seed=int(self.seed),
        )
        print(
            f"[DroneDataModule] Sub-sampled training: {n_batches} batches "
            f"× {batch_size} = {num_samples} pixels/epoch (of {train_size} "
            f"available), class-stratified, fresh resample each epoch."
        )
        return self._make_loader(
            self._train_idx, shuffle=False, sampler=sampler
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
            return self._make_loader(self._val_idx, shuffle=False)

        from src.data.soft_hypso import _RandomSubsetSampler

        n_batches = int(val_n_batches)
        num_samples = n_batches * batch_size
        sampler = _RandomSubsetSampler(
            n_total=val_size,
            num_samples=num_samples,
            base_seed=int(self.seed) + 1,
        )
        print(
            f"[DroneDataModule] Sub-sampled validation: {n_batches} batches "
            f"× {batch_size} = {num_samples} pixels/epoch (of {val_size} available), "
            f"fresh resample each epoch."
        )
        return self._make_loader(self._val_idx, shuffle=False, sampler=sampler)

    def test_dataloader(self) -> DataLoader:
        return self._make_loader(self._test_idx, shuffle=False)

    def full_image_loader(self, batch_size: Optional[int] = None) -> DataLoader:
        ps = int(self.cfg.patch_size)
        H = self._padded_cube.shape[0] - (ps // 2) * 2
        W = self._padded_cube.shape[1] - (ps // 2) * 2
        rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        coords = np.stack([rows.ravel(), cols.ravel()], axis=1)
        labels = np.zeros(len(coords), dtype=np.int64)
        sample = _Sample(coords=coords, labels=labels)
        ds = HSIPatchDataset(self._padded_cube, sample, ps)
        return DataLoader(
            ds,
            batch_size=batch_size or int(self.cfg.batch_size),
            shuffle=False,
            num_workers=int(self.cfg.num_workers),
            pin_memory=True,
        )
