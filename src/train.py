"""Training entry point for SpectralFormer on Indian Pines."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import MLFlowLogger
from sklearn.model_selection import StratifiedKFold

from src.data.drone import DroneDataModule
from src.data.indian_pines import IndianPinesDataModule
from src.data.soft_hypso import SoftHypsoDataModule
from src.models.lit_module import LitSpectralFormer


_DATAMODULE_REGISTRY = {
    "indian_pines": IndianPinesDataModule,
    "drone": DroneDataModule,
    "soft_hypso": SoftHypsoDataModule,
}


def _build_datamodule(data_cfg, seed: int):
    """Pick the LightningDataModule based on ``data.module``."""
    name = str(getattr(data_cfg, "module", "indian_pines")).lower()
    if name not in _DATAMODULE_REGISTRY:
        raise ValueError(
            f"Unknown data.module '{name}'. Available: {sorted(_DATAMODULE_REGISTRY)}"
        )
    return _DATAMODULE_REGISTRY[name](data_cfg, seed=seed)
from src.utils.metrics import all_metrics, confusion, per_class_accuracy
from src.utils.visualize import save_classification_map, save_confusion_matrix


class SamplerEpochCallback(pl.Callback):
    """Calls set_epoch on SoftHypsoDataModule's samplers each training epoch."""

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        dm = trainer.datamodule
        if dm is None:
            return
        epoch = trainer.current_epoch
        if getattr(dm, "_train_sampler", None) is not None:
            dm._train_sampler.set_epoch(epoch)
        if getattr(dm, "_val_sampler", None) is not None:
            dm._val_sampler.set_epoch(epoch)


class TestEvalCallback(pl.Callback):
    """Runs the full test set every *interval* epochs and logs OA/AA/Kappa to MLflow."""

    def __init__(self, interval: int = 1) -> None:
        super().__init__()
        self.interval = max(1, int(interval))

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if (trainer.current_epoch + 1) % self.interval != 0:
            return
        dm = trainer.datamodule
        if dm is None:
            return

        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        np_rng = np.random.get_state()

        loader = dm.test_dataloader()
        all_y, all_p = [], []
        device = pl_module.device
        pl_module.eval()
        with torch.no_grad():
            for x, y in loader:
                logits = pl_module(x.to(device))
                all_p.append(logits.argmax(dim=1).cpu().numpy())
                all_y.append(y.numpy())
        pl_module.train()

        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        np.random.set_state(np_rng)

        y_np = np.concatenate(all_y)
        p_np = np.concatenate(all_p)
        m = all_metrics(y_np, p_np, pl_module.num_classes)
        trainer.logger.log_metrics(
            {"test_oa": m["oa"], "test_aa": m["aa"], "test_kappa": m["kappa"]},
            step=trainer.current_epoch,
        )


_CV_SPLIT_MODES = {
    "kfold",
    "k_fold",
    "cross_validation",
    "cross-validation",
    "10_fold",
    "10-fold",
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SpectralFormer on Indian Pines")
    p.add_argument("--config", required=True, type=str, help="Path to YAML config")
    p.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotted overrides, e.g. model.embed_dim=128",
    )
    return p.parse_args(argv)


def load_config(path: str, overrides: List[str]) -> DictConfig:
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg  # type: ignore[return-value]


def flatten(cfg, prefix: str = "") -> dict:
    out = {}
    if isinstance(cfg, DictConfig) or isinstance(cfg, dict):
        for k, v in dict(cfg).items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            out.update(flatten(v, key))
    else:
        out[prefix] = cfg
    return out


def _cv_enabled(cfg: DictConfig) -> bool:
    split_mode = str(OmegaConf.select(cfg, "data.split.mode", default="")).lower()
    return bool(OmegaConf.select(cfg, "cross_validation.enabled", default=False)) or (
        split_mode in _CV_SPLIT_MODES
    )


def _cv_n_folds(cfg: DictConfig) -> int:
    value = OmegaConf.select(
        cfg,
        "cross_validation.n_folds",
        default=OmegaConf.select(cfg, "data.split.n_folds", default=10),
    )
    n_folds = int(value)
    if n_folds < 2:
        raise ValueError(f"Cross-validation requires at least 2 folds, got {n_folds}.")
    return n_folds


def _cv_val_ratio(cfg: DictConfig) -> float:
    value = OmegaConf.select(
        cfg,
        "cross_validation.val_ratio",
        default=OmegaConf.select(cfg, "data.split.val_ratio", default=0.1),
    )
    ratio = float(value)
    if ratio < 0.0 or ratio >= 1.0:
        raise ValueError(f"cross_validation.val_ratio must be in [0, 1), got {ratio}.")
    return ratio


def _cv_data_cfg(cfg: DictConfig) -> DictConfig:
    """Return a data config that can be setup before fold indices are applied."""
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    if "split" in data_cfg:
        data_cfg.split.mode = "percentage"
    return data_cfg


def _compute_class_weights(
    dm, num_classes: int
) -> Optional[torch.Tensor]:
    """Return inverse-frequency class weights from the training split, normalised to mean 1."""
    train_labels = dm._all_labels[dm._train_idx]
    if train_labels.ndim == 2:
        counts = np.array(train_labels.sum(axis=0), dtype=np.float64).ravel()
    else:
        counts = np.bincount(
            train_labels.astype(np.int64), minlength=num_classes
        ).astype(np.float64)
    counts = np.maximum(counts, 1e-8)
    w = 1.0 / counts
    w = w / w.mean()
    print(
        f"[class weights] "
        + ", ".join(f"cls{i}={v:.3f}" for i, v in enumerate(w))
    )
    return torch.tensor(w, dtype=torch.float32)


def _resolve_class_weights(
    cfg: DictConfig, dm, num_classes: int
) -> Optional[torch.Tensor]:
    """Return class weights according to config: none, manual, or auto-computed."""
    if not bool(getattr(cfg.optim, "weighted_ce_loss", False)):
        return None

    manual = getattr(cfg.optim, "class_weights", None)
    if manual is not None:
        w = np.array(list(manual), dtype=np.float64)
        if len(w) != num_classes:
            raise ValueError(
                f"optim.class_weights has {len(w)} entries but the dataset "
                f"has {num_classes} classes."
            )
        w = np.maximum(w, 0.0)
        w = w / w.mean().clip(1e-8)
        print(
            "[class weights] manual: "
            + ", ".join(f"cls{i}={v:.3f}" for i, v in enumerate(w))
        )
        return torch.tensor(w, dtype=torch.float32)

    return _compute_class_weights(dm, num_classes)


def _build_model_for_datamodule(cfg: DictConfig, dm) -> Tuple[LitSpectralFormer, int]:
    num_classes = int(cfg.model.num_classes) or dm.num_classes
    if dm.num_classes != num_classes:
        print(
            f"[warn] config.model.num_classes={num_classes} but dataset has "
            f"{dm.num_classes} classes. Using dataset value.",
            file=sys.stderr,
        )
        num_classes = dm.num_classes

    model_cfg = OmegaConf.create(dict(cfg.model))
    model_cfg.patch_size = int(cfg.data.patch_size)
    model_cfg.num_classes = num_classes

    class_weights = _resolve_class_weights(cfg, dm, num_classes)

    optim_cfg = cfg.optim
    n_train_scenes = int(getattr(dm, "num_train_scenes", 0) or 0)
    if n_train_scenes > 0:
        cfg_num_scenes = int(getattr(optim_cfg, "num_scenes", 0) or 0)
        if cfg_num_scenes != n_train_scenes:
            print(
                f"[num_scenes] overriding optim.num_scenes={cfg_num_scenes} -> "
                f"{n_train_scenes} (from datamodule training scenes).",
                file=sys.stderr,
            )
        optim_cfg = OmegaConf.create(dict(optim_cfg))
        optim_cfg.num_scenes = n_train_scenes

    model = LitSpectralFormer(
        model_cfg=model_cfg,
        optim_cfg=optim_cfg,
        num_bands=int(dm.num_bands),
        num_classes=num_classes,
        class_weights=class_weights,
    )
    return model, int(num_classes)


def _make_logger(cfg: DictConfig, run_name: Optional[str] = None) -> MLFlowLogger:
    return MLFlowLogger(
        experiment_name=str(cfg.mlflow.experiment_name),
        tracking_uri=str(cfg.mlflow.tracking_uri),
        run_name=run_name
        if run_name is not None
        else (cfg.mlflow.run_name if cfg.mlflow.run_name else None),
    )


def _log_resolved_config(cfg: DictConfig, logger: MLFlowLogger) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "resolved_config.yaml"
        OmegaConf.save(cfg, cfg_path)
        try:
            logger.experiment.log_artifact(logger.run_id, str(cfg_path))
        except Exception as e:  # pragma: no cover - non fatal
            print(f"[warn] could not log resolved config: {e}", file=sys.stderr)


def _log_parameter_table(model: torch.nn.Module, logger: MLFlowLogger) -> None:
    """Save a per-layer parameter CSV as an MLflow artifact."""
    df = parameter_table(model)
    with tempfile.TemporaryDirectory() as tmpdir:
        params_path = Path(tmpdir) / "parameter_table.csv"
        df[["name", "shape", "num_params", "trainable"]].to_csv(params_path, index=False)
        try:
            logger.experiment.log_artifact(logger.run_id, str(params_path))
        except Exception as e:  # pragma: no cover - non fatal
            print(f"[warn] could not log parameter table: {e}", file=sys.stderr)


def _build_trainer(cfg: DictConfig, logger: MLFlowLogger):
    es_cb = EarlyStopping(
        monitor=cfg.trainer.monitor_metric,
        mode=cfg.trainer.mode,
        patience=int(cfg.trainer.early_stopping_patience),
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    if int(cfg.trainer.early_stopping_patience) > 0:
        ckpt_cb = ModelCheckpoint(
            monitor=cfg.trainer.monitor_metric,
            mode=cfg.trainer.mode,
            save_top_k=1,
            filename=f"best-{{epoch:03d}}-{{{cfg.trainer.monitor_metric}:.4f}}",
        )
        callbacks = [ckpt_cb, es_cb, lr_cb]
    else:
        ckpt_cb = ModelCheckpoint(
            save_last=True,
            save_top_k=0,
            filename="last",
        )
        callbacks = [ckpt_cb, lr_cb]

    trainer = pl.Trainer(
        max_epochs=int(cfg.trainer.max_epochs),
        accelerator=str(cfg.trainer.accelerator),
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        deterministic=bool(cfg.trainer.deterministic),
        gradient_clip_val=float(cfg.trainer.gradient_clip_val),
        log_every_n_steps=int(cfg.trainer.log_every_n_steps),
        logger=logger,
        callbacks=callbacks,
    )
    return trainer, ckpt_cb


def _stratified_train_val_split(
    train_val_idx: np.ndarray,
    labels: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []

    for cls in np.unique(labels[train_val_idx]):
        cls_idx = train_val_idx[labels[train_val_idx] == cls].copy()
        rng.shuffle(cls_idx)
        if val_ratio <= 0.0 or len(cls_idx) < 2:
            n_val = 0
        else:
            n_val = max(1, int(round(len(cls_idx) * val_ratio)))
            n_val = min(n_val, len(cls_idx) - 1)
        if n_val:
            val_parts.append(cls_idx[:n_val])
        train_parts.append(cls_idx[n_val:])

    train_idx = np.concatenate(train_parts).astype(np.int64)
    val_idx = (
        np.concatenate(val_parts).astype(np.int64)
        if val_parts
        else np.array([], dtype=np.int64)
    )
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _spatial_kfold_indices(
    cfg: DictConfig, dm, n_folds: int, val_ratio: float, seed: int
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-fold (train, val, test) indices using spatially-grouped k-fold."""
    from src.data.soft_hypso import spatial_kfold_split

    scenes = list(getattr(dm, "_scenes", None) or [])
    if not scenes:
        raise ValueError(
            "cross_validation.mode='spatial_kfold' requires scene metadata "
            "(dm._scenes); the datamodule does not expose any scenes."
        )
    labels = np.asarray(dm._all_labels, dtype=np.int64)
    num_classes = int(dm.num_classes)

    ps = int(cfg.data.patch_size)
    spatial_cfg = OmegaConf.select(cfg, "data.split.spatial", default=None)
    if spatial_cfg is not None:
        sp_block = int(OmegaConf.select(spatial_cfg, "block_size", default=max(2 * ps, 16)))
        sp_buf = OmegaConf.select(spatial_cfg, "buffer", default=None)
        sp_match = bool(OmegaConf.select(spatial_cfg, "match_train_distribution", default=True))
    else:
        sp_block, sp_buf, sp_match = max(2 * ps, 16), None, True
    block_size = int(OmegaConf.select(cfg, "cross_validation.block_size", default=sp_block))
    buf_cfg = OmegaConf.select(cfg, "cross_validation.buffer", default=sp_buf)
    match_dist = bool(OmegaConf.select(cfg, "cross_validation.match_train_distribution", default=sp_match))
    buffer = ps - 1 if buf_cfg is None else int(buf_cfg)
    if block_size <= 4 * buffer:
        print(
            f"[cv] WARNING: block_size={block_size} is small relative to "
            f"buffer={buffer}; the patch-disjoint buffer will drop most test "
            f"pixels. Consider cross_validation.block_size >= {6 * buffer}.",
            flush=True,
        )

    print(
        f"[cv] spatial k-fold: block_size={block_size} buffer={buffer} "
        f"match_train_distribution={match_dist}",
        flush=True,
    )
    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        folds.append(
            spatial_kfold_split(
                scenes=scenes,
                hard_labels=labels,
                num_classes=num_classes,
                block_size=block_size,
                n_folds=n_folds,
                fold=f,
                buffer=buffer,
                val_ratio=val_ratio,
                match_train_distribution=match_dist,
                seed=seed,
            )
        )
    return folds


def _run_cross_validation(cfg: DictConfig) -> int:
    n_folds = _cv_n_folds(cfg)
    val_ratio = _cv_val_ratio(cfg)
    seed = int(cfg.seed)
    mode = str(OmegaConf.select(cfg, "cross_validation.mode", default="stratified")).lower()
    spatial = mode in {"spatial_kfold", "spatial_k_fold", "spatial"}

    base_dm = _build_datamodule(_cv_data_cfg(cfg), seed=seed)
    base_dm.prepare_data()
    base_dm.setup()

    labels = np.asarray(base_dm._all_labels, dtype=np.int64)

    if spatial:
        folds = _spatial_kfold_indices(cfg, base_dm, n_folds, val_ratio, seed)
        print(
            f"[cv] starting {n_folds}-fold SPATIAL cross-validation "
            f"(val_ratio={val_ratio:.3f})",
            flush=True,
        )
    else:
        _, class_counts = np.unique(labels, return_counts=True)
        min_class_count = int(class_counts.min())
        if min_class_count < n_folds:
            raise ValueError(
                f"Cannot run {n_folds}-fold cross-validation: the smallest class "
                f"has only {min_class_count} samples."
            )
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = []
        for fold, (train_val_idx, test_idx) in enumerate(
            splitter.split(np.zeros(len(labels)), labels), start=1
        ):
            train_idx, val_idx = _stratified_train_val_split(
                train_val_idx.astype(np.int64),
                labels,
                val_ratio=val_ratio,
                seed=seed + fold,
            )
            folds.append((train_idx, val_idx, test_idx.astype(np.int64)))
        print(
            f"[cv] starting {n_folds}-fold stratified cross-validation "
            f"(val_ratio={val_ratio:.3f})",
            flush=True,
        )

    fold_results: List[Dict[str, float]] = []
    base_run_name = cfg.mlflow.run_name if cfg.mlflow.run_name else "cross_validation"

    for fold, (train_idx, val_idx, test_idx) in enumerate(folds, start=1):
        if int(cfg.trainer.early_stopping_patience) > 0 and len(val_idx) == 0:
            raise ValueError(
                "Cross-validation produced an empty validation split while "
                "early stopping is enabled. Set cross_validation.val_ratio > 0 "
                "or trainer.early_stopping_patience=0."
            )

        print(
            f"[cv] fold {fold}/{n_folds}: "
            f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )

        dm = _build_datamodule(_cv_data_cfg(cfg), seed=seed)
        dm.prepare_data()
        dm.setup()
        dm._train_idx = train_idx
        dm._val_idx = val_idx
        dm._test_idx = test_idx.astype(np.int64)

        pl.seed_everything(seed + fold, workers=True)
        model, _num_classes = _build_model_for_datamodule(cfg, dm)
        _fold_df = parameter_table(model)
        _fold_total = int(_fold_df["num_params"].sum())
        _fold_trainable = int(_fold_df.loc[_fold_df["trainable"], "num_params"].sum())
        run_name = f"{base_run_name}_fold_{fold:02d}_of_{n_folds:02d}"
        logger = _make_logger(cfg, run_name=run_name)
        logger.log_hyperparams(
            {
                **flatten(cfg),
                "cross_validation.enabled": True,
                "cross_validation.n_folds": n_folds,
                "cross_validation.fold": fold,
                "cross_validation.val_ratio": val_ratio,
                "cross_validation.train_samples": int(len(train_idx)),
                "cross_validation.val_samples": int(len(val_idx)),
                "cross_validation.test_samples": int(len(test_idx)),
                "model/total_params": _fold_total,
                "model/trainable_params": _fold_trainable,
                "model/frozen_params": _fold_total - _fold_trainable,
            }
        )
        _log_resolved_config(cfg, logger)

        trainer, ckpt_cb = _build_trainer(cfg, logger)
        trainer.fit(model, datamodule=dm)
        ckpt_path = (
            getattr(ckpt_cb, "best_model_path", None)
            or getattr(ckpt_cb, "last_model_path", None)
            or None
        )
        test_results = trainer.test(model, datamodule=dm, ckpt_path=ckpt_path)
        result = test_results[0] if test_results else {}
        fold_metrics = {
            key: float(value)
            for key, value in result.items()
            if key.startswith("test_") and isinstance(value, (int, float))
        }
        fold_results.append(fold_metrics)
        print(f"[cv] fold {fold}/{n_folds} results: {fold_metrics}", flush=True)

    metric_keys = sorted({k for result in fold_results for k in result})
    summary: Dict[str, float] = {}
    for key in metric_keys:
        values = np.array(
            [result[key] for result in fold_results if key in result],
            dtype=np.float64,
        )
        if len(values) == 0:
            continue
        summary[f"cv_{key}_mean"] = float(values.mean())
        summary[f"cv_{key}_std"] = float(values.std(ddof=0))

    if summary:
        summary_logger = _make_logger(cfg, run_name=f"{base_run_name}_summary")
        summary_logger.log_hyperparams(
            {
                **flatten(cfg),
                "cross_validation.enabled": True,
                "cross_validation.n_folds": n_folds,
                "cross_validation.val_ratio": val_ratio,
                "model/total_params": _fold_total,
                "model/trainable_params": _fold_trainable,
                "model/frozen_params": _fold_total - _fold_trainable,
            }
        )
        summary_logger.log_metrics(summary)

    print("[cv] summary:", summary, flush=True)
    return 0


def _loco_enabled(cfg: DictConfig) -> bool:
    """Return True when leave-one-cube-out cross-validation is requested."""
    return bool(OmegaConf.select(cfg, "cross_validation.enabled", default=False)) and (
        str(OmegaConf.select(cfg, "cross_validation.mode", default="")).lower() == "loco"
    )


def _run_loco_cv(cfg: DictConfig) -> int:
    """Leave-one-cube-out cross-validation: holds each cube out as test, trains, logs mean +/- std."""
    from src.data.soft_hypso import _list_npy, _hypso_key, _HYPSO_CUBE_SUFFIX

    cube_dir = Path(cfg.data.train_val_dir_cube)
    cube_files = sorted(
        p for p in cube_dir.iterdir() if p.suffix == ".npy"
    )
    all_cube_ids = [_hypso_key(cf.stem, _HYPSO_CUBE_SUFFIX) for cf in cube_files]

    if not all_cube_ids:
        raise RuntimeError(f"No .npy cube files found in {cube_dir}")

    seed = int(cfg.seed)
    base_run_name = cfg.mlflow.run_name if cfg.mlflow.run_name else "loco_cv"
    fold_results: List[Dict[str, float]] = []

    n_cubes = len(all_cube_ids)
    rotate_val = bool(
        OmegaConf.select(cfg, "cross_validation.rotate_val_scene", default=False)
    )

    fixed_val_cubes: List[str] = []
    if not rotate_val:
        fixed_val_cubes = [
            str(v).strip()
            for v in (OmegaConf.select(cfg, "data.split.val_cubes", default=[]) or [])
            if str(v).strip()
        ]
    if fixed_val_cubes:
        before = len(all_cube_ids)
        all_cube_ids = [
            c for c in all_cube_ids
            if not any(v in c for v in fixed_val_cubes)
        ]
        n_cubes = len(all_cube_ids)
        print(
            f"[loco] reserving {fixed_val_cubes} as fixed validation scenes; "
            f"rotating test cube over remaining {n_cubes} of {before} scenes",
            flush=True,
        )

    print(
        f"[loco] starting leave-one-cube-out CV over {n_cubes} scenes"
        f"{' (rotating validation scene)' if rotate_val else ''}",
        flush=True,
    )

    for fold, cube_id in enumerate(all_cube_ids, start=1):
        split_override: Dict[str, Any] = {
            "mode": "leave_cubes_out",
            "held_out_cubes": [cube_id],
        }
        val_cube = ""
        if rotate_val and n_cubes >= 2:
            val_cube = all_cube_ids[fold % n_cubes]
            split_override["val_cubes"] = [val_cube]
            print(
                f"[loco] fold {fold}/{n_cubes}: test cube = {cube_id}  "
                f"val cube = {val_cube}",
                flush=True,
            )
        else:
            print(
                f"[loco] fold {fold}/{n_cubes}: held-out cube = {cube_id}",
                flush=True,
            )

        fold_cfg = OmegaConf.merge(
            cfg,
            OmegaConf.create({"data": {"split": split_override}}),
        )

        pl.seed_everything(seed + fold, workers=True)

        dm = _build_datamodule(fold_cfg.data, seed=seed + fold)
        dm.prepare_data()
        dm.setup()

        model, _ = _build_model_for_datamodule(fold_cfg, dm)
        run_name = f"{base_run_name}_loco_{fold:02d}_of_{len(all_cube_ids):02d}"
        logger = _make_logger(fold_cfg, run_name=run_name)
        logger.log_hyperparams(
            {
                **flatten(fold_cfg),
                "loco_cv.fold": fold,
                "loco_cv.held_out_cube": cube_id,
                "loco_cv.val_cube": val_cube,
            }
        )
        try:
            logger.experiment.set_tag(logger.run_id, "test_scene", cube_id)
            if val_cube:
                logger.experiment.set_tag(logger.run_id, "val_scene", val_cube)
        except Exception as e:  # pragma: no cover - non fatal
            print(f"[warn] could not set MLflow scene tags: {e}", file=sys.stderr)

        trainer, ckpt_cb = _build_trainer(fold_cfg, logger)
        trainer.fit(model, datamodule=dm)
        ckpt_path = (
            getattr(ckpt_cb, "best_model_path", None)
            or getattr(ckpt_cb, "last_model_path", None)
            or None
        )
        print(
            f"[loco] >>> TESTING on held-out scene = {cube_id} "
            f"(fold {fold}/{n_cubes})",
            flush=True,
        )
        test_results = trainer.test(model, datamodule=dm, ckpt_path=ckpt_path)
        result = test_results[0] if test_results else {}
        fold_metrics = {
            k: float(v)
            for k, v in result.items()
            if k.startswith("test_") and isinstance(v, (int, float))
        }
        fold_results.append(fold_metrics)
        print(f"[loco] fold {fold} results: {fold_metrics}", flush=True)

    metric_keys = sorted({k for r in fold_results for k in r})
    summary: Dict[str, float] = {}
    for key in metric_keys:
        values = np.array(
            [r[key] for r in fold_results if key in r], dtype=np.float64
        )
        if len(values):
            summary[f"loco_{key}_mean"] = float(values.mean())
            summary[f"loco_{key}_std"] = float(values.std(ddof=0))

    if summary:
        summary_logger = _make_logger(cfg, run_name=f"{base_run_name}_loco_summary")
        summary_logger.log_hyperparams({**flatten(cfg), "loco_cv.n_folds": len(all_cube_ids)})
        summary_logger.log_metrics(summary)

    print("[loco] summary:", summary, flush=True)
    return 0


def _predict_indices(
    model: LitSpectralFormer,
    dm,
    idx: np.ndarray,
) -> np.ndarray:
    device = next(model.parameters()).device
    loader = dm._make_loader(idx, shuffle=False)
    preds: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.float().to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    if not preds:
        return np.array([], dtype=np.int64)
    return np.concatenate(preds).astype(np.int64)

from collections import defaultdict
from pathlib import Path
import pandas as pd
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


def parameter_table(model: torch.nn.Module) -> pd.DataFrame:
    rows = []

    for name, p in model.named_parameters():
        parts = name.split(".")

        rows.append({
            "name": name,
            "shape": tuple(p.shape),
            "num_params": p.numel(),
            "trainable": p.requires_grad,
            "level_1": parts[0] if len(parts) >= 1 else "",
            "level_2": ".".join(parts[:2]) if len(parts) >= 2 else parts[0],
            "level_3": ".".join(parts[:3]) if len(parts) >= 3 else ".".join(parts),
            "level_4": ".".join(parts[:4]) if len(parts) >= 4 else ".".join(parts),
        })

    return pd.DataFrame(rows)


def grouped_parameter_table(
    model: torch.nn.Module,
    level: int = 2,
    trainable_only: bool = True,
) -> pd.DataFrame:
    groups = defaultdict(int)

    for name, p in model.named_parameters():
        if trainable_only and not p.requires_grad:
            continue

        key = ".".join(name.split(".")[:level])
        groups[key] += p.numel()

    df = pd.DataFrame(
        [{"module": k, "num_params": v} for k, v in groups.items()]
    )

    if len(df) == 0:
        return df

    df = df.sort_values("num_params", ascending=False)
    df["percent"] = 100 * df["num_params"] / df["num_params"].sum()
    return df


def print_parameter_report(model: torch.nn.Module, level: int = 2):
    full_df = parameter_table(model)

    total = full_df["num_params"].sum()
    trainable = full_df.loc[full_df["trainable"], "num_params"].sum()
    frozen = total - trainable

    print("\n================ Parameter report ================")
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters:    {frozen:,}")

    grouped_df = grouped_parameter_table(model, level=level, trainable_only=True)

    print(f"\nTrainable parameters grouped by first {level} name parts:")
    print(grouped_df.to_string(index=False))

    print("\nIndividual parameter tensors:")
    print(
        full_df[["name", "shape", "num_params", "trainable"]]
        .sort_values("num_params", ascending=False)
        .to_string(index=False)
    )

    return full_df, grouped_df
import random
def main(argv: Optional[List[str]] = None) -> int:
    pl.seed_everything(42, workers=True)
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    _orig_torch_load = torch.load
    torch.load = lambda *a, **kw: _orig_torch_load(*a, **{**kw, "weights_only": False})

    pl.seed_everything(int(cfg.seed), workers=True)
    if _loco_enabled(cfg):
        return _run_loco_cv(cfg)
    if _cv_enabled(cfg):
        return _run_cross_validation(cfg)

    dm = _build_datamodule(cfg.data, seed=int(cfg.seed))
    dm.prepare_data()
    dm.setup()

    num_classes = int(cfg.model.num_classes) or dm.num_classes
    if dm.num_classes != num_classes:
        print(
            f"[warn] config.model.num_classes={num_classes} but dataset has "
            f"{dm.num_classes} classes. Using dataset value.",
            file=sys.stderr,
        )
        num_classes = dm.num_classes

    model_cfg = OmegaConf.create(dict(cfg.model))
    model_cfg.patch_size = int(cfg.data.patch_size)
    model_cfg.num_classes = num_classes

    class_weights = _resolve_class_weights(cfg, dm, num_classes)

    optim_cfg = cfg.optim
    n_train_scenes = int(getattr(dm, "num_train_scenes", 0) or 0)
    if n_train_scenes > 0:
        cfg_num_scenes = int(getattr(optim_cfg, "num_scenes", 0) or 0)
        if cfg_num_scenes != n_train_scenes:
            print(
                f"[num_scenes] overriding optim.num_scenes={cfg_num_scenes} -> "
                f"{n_train_scenes} (from datamodule training scenes).",
                file=sys.stderr,
            )
        optim_cfg = OmegaConf.create(dict(optim_cfg))
        optim_cfg.num_scenes = n_train_scenes

    model = LitSpectralFormer(
        model_cfg=model_cfg,
        optim_cfg=optim_cfg,
        num_bands=int(dm.num_bands),
        num_classes=num_classes,
        class_weights=class_weights,
    )
    full_df, _ = print_parameter_report(model, level=2)

    mlf_logger = MLFlowLogger(
        experiment_name=str(cfg.mlflow.experiment_name),
        tracking_uri=str(cfg.mlflow.tracking_uri),
        run_name=cfg.mlflow.run_name if cfg.mlflow.run_name else None,
    )
    mlf_logger.log_hyperparams(flatten(cfg))

    _total_params = int(full_df["num_params"].sum())
    _trainable_params = int(full_df.loc[full_df["trainable"], "num_params"].sum())
    mlf_logger.log_hyperparams({
        "model/total_params": _total_params,
        "model/trainable_params": _trainable_params,
        "model/frozen_params": _total_params - _trainable_params,
    })

    _log_resolved_config(cfg, mlf_logger)
    _log_parameter_table(model, mlf_logger)


    lr_cb = LearningRateMonitor(logging_interval="epoch")

    val_ratio = float(OmegaConf.select(cfg, "data.split.val_ratio", default=0.0))
    use_early_stopping = int(cfg.trainer.early_stopping_patience) > 0 and val_ratio > 0.0

    _tee = OmegaConf.select(cfg, "trainer.test_every_epoch", default=False)
    test_interval = int(_tee) if not isinstance(_tee, bool) else (1 if _tee else 0)
    extra_cbs = [SamplerEpochCallback()]
    if test_interval > 0:
        extra_cbs.append(TestEvalCallback(interval=test_interval))

    if use_early_stopping:
        es_cb = EarlyStopping(
            monitor=cfg.trainer.monitor_metric,
            mode=cfg.trainer.mode,
            patience=int(cfg.trainer.early_stopping_patience),
        )
        ckpt_cb = ModelCheckpoint(
            monitor=cfg.trainer.monitor_metric,
            mode=cfg.trainer.mode,
            save_top_k=1,
            filename=f"best-{{epoch:03d}}-{{{cfg.trainer.monitor_metric}:.4f}}",
        )
        trainer = pl.Trainer(
            max_epochs=int(cfg.trainer.max_epochs),
            accelerator=str(cfg.trainer.accelerator),
            devices=cfg.trainer.devices,
            precision=cfg.trainer.precision,
            deterministic=bool(cfg.trainer.deterministic),
            gradient_clip_val=float(cfg.trainer.gradient_clip_val),
            log_every_n_steps=int(cfg.trainer.log_every_n_steps),
            logger=mlf_logger,
            callbacks=[ckpt_cb, es_cb, lr_cb, *extra_cbs],
        )
    else:
        ckpt_cb = ModelCheckpoint(
            save_last=True,
            save_top_k=0,
            filename="last",
        )
        trainer = pl.Trainer(
            max_epochs=int(cfg.trainer.max_epochs),
            accelerator=str(cfg.trainer.accelerator),
            devices=cfg.trainer.devices,
            precision=cfg.trainer.precision,
            deterministic=bool(cfg.trainer.deterministic),
            gradient_clip_val=float(cfg.trainer.gradient_clip_val),
            log_every_n_steps=int(cfg.trainer.log_every_n_steps),
            logger=mlf_logger,
            callbacks=[ckpt_cb, lr_cb, *extra_cbs],
        )

    trainer.fit(model, datamodule=dm)

    ckpt_path = (
        getattr(ckpt_cb, "best_model_path", None)
        or getattr(ckpt_cb, "last_model_path", None)
        or None
    )
    test_results = trainer.test(model, datamodule=dm, ckpt_path=ckpt_path)
    print("Test results:", test_results)

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
