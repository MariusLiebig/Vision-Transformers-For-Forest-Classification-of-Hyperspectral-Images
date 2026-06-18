"""Load an MLflow checkpoint by run id and run inference on hyperspectral data."""
from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf

from src.data.drone import DroneDataModule, _list_npy, _load_cube
from src.data.indian_pines import (
    HSIPatchDataset,
    IndianPinesDataModule,
    _Sample,
    load_mat,
    mirror_pad,
    normalize_cube,
)
from src.data.soft_hypso import SoftHypsoDataModule
from src.models.lit_module import LitSpectralFormer
from src.utils.metrics import all_metrics, confusion, per_class_accuracy
from src.utils.visualize import (
    load_scene_latlon,
    save_classification_map,
    save_confusion_matrix,
)


_DATAMODULE_REGISTRY = {
    "indian_pines": IndianPinesDataModule,
    "ip": IndianPinesDataModule,
    "drone": DroneDataModule,
    "soft_hypso": SoftHypsoDataModule,
}

_DATAMODULE_ALIASES = {
    "indianpines": "indian_pines",
    "indian-pines": "indian_pines",
    "ip": "indian_pines",
    "drone_test": "drone",
    "drone-test": "drone",
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Load a checkpoint from an MLflow run and run inference."
    )
    p.add_argument("--config", required=True, help="Path to the config YAML.")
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
    return cfg


def _clone_cfg(cfg: DictConfig) -> DictConfig:
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def _optional_str(value) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() in {"none", "null"} else text


def _normalise_datamodule_name(value: Any) -> str:
    name = str(value).strip().lower()
    return _DATAMODULE_ALIASES.get(name, name)


def _cfg_value(cfg: DictConfig, *keys: str) -> Optional[Any]:
    for key in keys:
        if key in cfg:
            value = cfg.get(key)
            if _optional_str(value) is not None:
                return value
    return None


def _infer_mat_key(cfg_test: DictConfig, kind: str) -> str:
    if kind == "cube":
        value = _cfg_value(cfg_test.data_infer, "image_key", "cube_key")
        value = value if value is not None else _cfg_value(cfg_test.data, "image_key")
        hint = "data.image_key or data_infer.image_key/cube_key"
    elif kind == "labels":
        value = _cfg_value(cfg_test.data_infer, "gt_key", "labels_key", "label_key")
        value = value if value is not None else _cfg_value(cfg_test.data, "gt_key")
        hint = "data.gt_key or data_infer.gt_key/labels_key"
    else:
        raise ValueError(f"Unknown .mat key kind: {kind}")

    key = _optional_str(value)
    if key is None:
        raise KeyError(f"MAT inference requires {hint}.")
    return key


def _path_from_uri(uri: Optional[str]) -> Optional[Path]:
    uri = _optional_str(uri)
    if uri is None:
        return None
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme:
        return None
    return Path(uri).expanduser()


def _use_resolved_config(cfg_test: DictConfig) -> bool:
    value = cfg_test.infer.get("use_resolved_config", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _merge_source_resolved_config(client, cfg_test: DictConfig) -> DictConfig:
    """Merge the training run's resolved config into the inference config."""
    if not _use_resolved_config(cfg_test):
        return cfg_test

    run_id = str(cfg_test.infer.run_id)
    local_infer = _clone_cfg(cfg_test.infer)
    local_data_infer = (
        _clone_cfg(cfg_test.data_infer) if "data_infer" in cfg_test else None
    )

    try:
        resolved_path = client.download_artifacts(run_id, "resolved_config.yaml")
    except Exception as ex:
        print(
            f"[infer] resolved_config.yaml not found for run {run_id}; "
            f"using --config as provided ({ex})",
            file=sys.stderr,
        )
        return cfg_test

    resolved_cfg = OmegaConf.load(resolved_path)
    merged = OmegaConf.merge(cfg_test, resolved_cfg)
    merged.infer = local_infer
    if local_data_infer is not None:
        merged.data_infer = local_data_infer

    print(f"[infer] merged source resolved config: {resolved_path}")
    return merged


def _choose_checkpoint(paths: List[Path]) -> Optional[Path]:
    checkpoints = sorted({p for p in paths if p.is_file() and p.suffix == ".ckpt"})
    if not checkpoints:
        return None
    best = [p for p in checkpoints if p.name.startswith("best")]
    return sorted(best or checkpoints)[-1]


def _checkpoint_search_roots(client, infer_cfg: DictConfig) -> List[Path]:
    run_id = str(infer_cfg.run_id)
    experiment_id = _optional_str(infer_cfg.get("experiment_id"))
    roots: List[Path] = []

    try:
        run = client.get_run(run_id)
        experiment_id = experiment_id or str(run.info.experiment_id)
        artifact_path = _path_from_uri(run.info.artifact_uri)
        if artifact_path is not None:
            roots.append(artifact_path)
    except Exception:
        pass

    tracking_path = _path_from_uri(infer_cfg.get("tracking_uri"))
    if experiment_id is not None:
        roots.append(Path(experiment_id) / run_id)
        if tracking_path is not None:
            roots.append(tracking_path / experiment_id / run_id)
            roots.append(tracking_path / experiment_id / run_id / "artifacts")
            roots.append(tracking_path.parent / experiment_id / run_id)

    unique_roots: List[Path] = []
    for root in roots:
        root = root.expanduser()
        if root not in unique_roots:
            unique_roots.append(root)
    return unique_roots


def _resolve_checkpoint(client, infer_cfg: DictConfig) -> str:
    """Return a local path to the .ckpt file from cfg_test.infer."""
    run_id = str(infer_cfg.run_id)
    requested = _optional_str(infer_cfg.get("checkpoint"))
    search_roots = _checkpoint_search_roots(client, infer_cfg)

    if requested is not None:
        requested_path = Path(requested).expanduser()
        local_candidates = [requested_path]
        if not requested_path.is_absolute():
            local_candidates.append(Path.cwd() / requested_path)
            local_candidates.extend(root / requested_path for root in search_roots)
        chosen = _choose_checkpoint(local_candidates)
        if chosen is not None:
            print(f"[infer] using checkpoint file: {chosen}")
            return str(chosen)

        try:
            return client.download_artifacts(run_id, requested)
        except Exception as ex:
            raise FileNotFoundError(
                f"Configured infer.checkpoint={requested!r} was not found as a "
                "local file and could not be downloaded as an MLflow artifact."
            ) from ex

    candidates: List[str] = []

    def _walk(path: str = "") -> None:
        for f in client.list_artifacts(run_id, path):
            if f.is_dir:
                _walk(f.path)
            elif f.path.endswith(".ckpt"):
                candidates.append(f.path)

    try:
        _walk()
    except Exception:
        candidates = []
    if candidates:
        best = [c for c in candidates if Path(c).name.startswith("best")]
        chosen = sorted(best or candidates)[-1]
        print(f"[infer] using checkpoint artifact: {chosen}")
        return client.download_artifacts(run_id, chosen)
    print(search_roots)
    local_candidates: List[Path] = []
    for root in search_roots:
        if root.is_dir():
            local_candidates.extend(root.rglob("*.ckpt"))
    chosen_path = _choose_checkpoint(local_candidates)
    if chosen_path is not None:
        print(f"[infer] using checkpoint file: {chosen_path}")
        return str(chosen_path)

    raise FileNotFoundError(
        f"No .ckpt checkpoint found for run {run_id}. Set infer.checkpoint "
        "to a local .ckpt path or an MLflow artifact path."
    )

def _path_dir_for_datamodule(path_value: str, tmp_root: Path, subdir: str) -> str:
    path = Path(path_value).expanduser()
    if path.is_dir():
        return str(path)
    if not path.is_file():
        raise FileNotFoundError(f"Inference path does not exist: {path}")
    target_dir = tmp_root / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    link_path = target_dir / path.name
    link_path.symlink_to(path.resolve())
    return str(target_dir)


def _build_infer_datamodule_cfg(
    cfg_test: DictConfig,
    hparams: Dict[str, Any],
    tmp_root: Path,
) -> DictConfig:
    data_cfg = OmegaConf.merge(
        OmegaConf.create(OmegaConf.to_container(cfg_test.data, resolve=True)),
        OmegaConf.create(hparams.get("data", {})),
    )
    infer_module = _optional_str(cfg_test.data_infer.get("module"))
    if infer_module is not None:
        data_cfg.module = infer_module
    elif "module" not in data_cfg:
        data_cfg.module = cfg_test.data.get("module", "indian_pines")
    if "batch_size" not in data_cfg:
        data_cfg.batch_size = int(cfg_test.infer.get("batch_size", 256))
    if "num_workers" not in data_cfg:
        data_cfg.num_workers = int(cfg_test.infer.get("num_workers", 0))

    data_cfg.batch_size = int(cfg_test.infer.get("batch_size", data_cfg.batch_size))
    data_cfg.num_workers = int(cfg_test.infer.get("num_workers", data_cfg.num_workers))
    data_cfg.module = _normalise_datamodule_name(data_cfg.module)

    cube_path = cfg_test.data_infer.get(
        "cube", cfg_test.data_infer.get("infer_dir_cube", None)
    )
    labels_path = cfg_test.data_infer.get(
        "labels", cfg_test.data_infer.get("infer_dir_labels", None)
    )
    if cube_path is None or labels_path is None:
        raise KeyError(
            "Inference through the training DataModule requires "
            "data_infer.cube and data_infer.labels."
        )
    if str(data_cfg.module) == "indian_pines":
        data_cfg.image_path = str(cube_path)
        data_cfg.gt_path = str(labels_path)
        data_cfg.image_key = _infer_mat_key(cfg_test, "cube")
        data_cfg.gt_key = _infer_mat_key(cfg_test, "labels")
        return data_cfg

    data_cfg.train_val_dir_cube = _path_dir_for_datamodule(
        str(cube_path), tmp_root, "cubes"
    )
    data_cfg.train_val_dir_labels = _path_dir_for_datamodule(
        str(labels_path), tmp_root, "labels"
    )
    reproduce_split = bool(cfg_test.infer.get("use_train_split", False))
    if not reproduce_split:
        data_cfg.split = OmegaConf.create({
            "mode": "percentage",
            "train_ratio": 0.0,
            "val_ratio": 0.0,
            "train_per_class": 0,
            "val_per_class": 0,
        })
    return data_cfg


def _build_datamodule(data_cfg: DictConfig, seed: int):
    module_name = _normalise_datamodule_name(
        data_cfg.get("module", "indian_pines")
    )
    if module_name not in _DATAMODULE_REGISTRY:
        raise ValueError(
            "Inference DataModule loading is supported for "
            f"{sorted(_DATAMODULE_REGISTRY)}, got {module_name!r}."
        )
    dm = _DATAMODULE_REGISTRY[module_name](data_cfg, seed=seed)
    dm.prepare_data()
    dm.setup()
    return dm


def _infer_labels_path(cfg_test: DictConfig) -> Optional[str]:
    return _optional_str(
        cfg_test.data_infer.get(
            "labels", cfg_test.data_infer.get("infer_dir_labels", None)
        )
    )


def _infer_cube_path(cfg_test: DictConfig) -> str:
    cube_path = cfg_test.data_infer.get(
        "cube", cfg_test.data_infer.get("infer_dir_cube", None)
    )
    cube_path = _optional_str(cube_path)
    if cube_path is None:
        raise KeyError("Inference requires data_infer.cube.")
    return cube_path


def _cube_files_from_path(path_value: str) -> List[Path]:
    path = Path(path_value).expanduser()
    if path.is_file():
        if path.suffix.lower() not in {".npy", ".mat"}:
            raise ValueError(f"Expected a .npy or .mat cube file, got: {path}")
        return [path]
    if path.is_dir():
        return _list_npy(path)
    raise FileNotFoundError(f"Inference cube path does not exist: {path}")


def _load_infer_cube(path: Path, cfg_test: DictConfig) -> np.ndarray:
    if path.suffix.lower() == ".mat":
        arr = load_mat(str(path), _infer_mat_key(cfg_test, "cube"))
        if arr.ndim != 3:
            raise ValueError(
                f"Expected a 3-D cube (H, W, B) in {path}, got shape {arr.shape}"
            )
        return np.ascontiguousarray(arr)
    return _load_cube(path)


def _build_unlabelled_inference_data(
    cfg_test: DictConfig,
    hparams: Dict[str, Any],
) -> tuple[DictConfig, np.ndarray, np.ndarray, List[dict], int]:
    data_cfg = OmegaConf.create(hparams.get("data", {}))
    if "batch_size" not in data_cfg:
        data_cfg.batch_size = int(cfg_test.infer.get("batch_size", 256))
    if "num_workers" not in data_cfg:
        data_cfg.num_workers = int(cfg_test.infer.get("num_workers", 0))
    if "patch_size" not in data_cfg:
        data_cfg.patch_size = int(cfg_test.data.patch_size)
    if "normalization" not in data_cfg:
        data_cfg.normalization = str(cfg_test.data.get("normalization", "standard"))

    data_cfg.batch_size = int(cfg_test.infer.get("batch_size", data_cfg.batch_size))
    data_cfg.num_workers = int(cfg_test.infer.get("num_workers", data_cfg.num_workers))

    cube_files = _cube_files_from_path(_infer_cube_path(cfg_test))
    cubes = [_load_infer_cube(path, cfg_test) for path in cube_files]
    if not cubes:
        raise FileNotFoundError("No inference cubes found.")

    bands = int(cubes[0].shape[-1])
    for i, cube in enumerate(cubes):
        if cube.shape[-1] != bands:
            raise ValueError(
                f"Cube {i} has {cube.shape[-1]} bands but cube 0 has {bands}."
            )

    norm = str(getattr(data_cfg, "normalization", "standard"))
    cubes = [normalize_cube(cube, norm) for cube in cubes]

    ps = int(data_cfg.patch_size)
    pad = ps // 2
    padded = [mirror_pad(cube, pad) for cube in cubes]
    max_w = max(cube.shape[1] for cube in padded)
    padded = [
        np.pad(
            cube,
            ((0, 0), (0, max_w - cube.shape[1]), (0, 0)),
            mode="constant",
        )
        if cube.shape[1] != max_w
        else cube
        for cube in padded
    ]
    padded_cube = np.concatenate(padded, axis=0).astype(np.float32)

    all_coords: List[np.ndarray] = []
    scenes: List[dict] = []
    row_offset = 0
    running = 0
    for cube_path, cube, padded_single in zip(cube_files, cubes, padded):
        H, W = cube.shape[:2]
        rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        rows = rows.ravel().astype(np.int64)
        cols = cols.ravel().astype(np.int64)
        coords = np.stack([rows + row_offset, cols], axis=1)
        all_coords.append(coords)
        scenes.append(
            {
                "name": Path(cube_path).stem,
                "H": int(H),
                "W": int(W),
                "row_offset": int(row_offset),
                "local_rows": rows,
                "local_cols": cols,
                "sample_start": int(running),
                "sample_end": int(running + len(rows)),
            }
        )
        running += len(rows)
        row_offset += padded_single.shape[0]

    coords = np.concatenate(all_coords, axis=0)
    print(
        f"[infer] unlabelled full-cube inference: cubes={len(cube_files)} "
        f"bands={bands} samples={len(coords)} virtual_cube={padded_cube.shape}"
    )
    return data_cfg, padded_cube, coords, scenes, bands


def _make_unlabelled_loader(
    padded_cube: np.ndarray,
    coords: np.ndarray,
    data_cfg: DictConfig,
) -> DataLoader:
    labels = np.zeros(len(coords), dtype=np.int64)
    sample = _Sample(coords=coords, labels=labels)
    ds = HSIPatchDataset(padded_cube, sample, int(data_cfg.patch_size))
    return DataLoader(
        ds,
        batch_size=int(data_cfg.batch_size),
        shuffle=False,
        num_workers=int(data_cfg.num_workers),
        pin_memory=True,
        drop_last=False,
        persistent_workers=int(data_cfg.num_workers) > 0,
    )


def _checkpoint_hparams(ckpt_path: str) -> Dict[str, Any]:
    checkpoint = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    hparams = checkpoint.get("hyper_parameters", {})
    if not isinstance(hparams, dict):
        return {}
    return hparams


def _parse_mlflow_param(value: str) -> Any:
    text = str(value)
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def _run_hparams(client, run_id: str) -> Dict[str, Any]:
    flat_params = client.get_run(run_id).data.params
    hparams: Dict[str, Any] = {}
    for key, value in flat_params.items():
        parts = key.split(".")
        target = hparams
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = _parse_mlflow_param(value)
    return hparams


def _config_hparams(cfg_test: DictConfig) -> Dict[str, Any]:
    hparams: Dict[str, Any] = {}
    for key in ("seed", "data", "model", "optim", "trainer"):
        if key in cfg_test:
            value = cfg_test[key]
            hparams[key] = (
                OmegaConf.to_container(value, resolve=True)
                if OmegaConf.is_config(value)
                else value
            )
    return hparams


def _merge_hparams(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_hparams(merged[key], value)
        else:
            merged[key] = value
    return merged


def _model_init_args(cfg_test: DictConfig, hparams: Dict[str, Any]) -> dict:
    model_cfg = OmegaConf.create(
        hparams.get("model", OmegaConf.to_container(cfg_test.model, resolve=True))
    )
    optim_cfg = OmegaConf.create(
        hparams.get("optim", OmegaConf.to_container(cfg_test.optim, resolve=True))
    )
    if not hasattr(model_cfg, "patch_size"):
        model_cfg.patch_size = int(
            hparams.get("data", {}).get("patch_size", cfg_test.data.patch_size)
        )

    num_bands = hparams.get("num_bands", cfg_test.infer.get("num_bands", None))
    if num_bands is None:
        raise ValueError(
            "Checkpoint does not contain num_bands. Set infer.num_bands in the config."
        )

    num_classes = hparams.get("num_classes", cfg_test.model.get("num_classes", None))
    if num_classes is None or int(num_classes) == 0:
        raise ValueError(
            "Checkpoint does not contain num_classes. Set model.num_classes in the config."
        )

    return {
        "model_cfg": model_cfg,
        "optim_cfg": optim_cfg,
        "num_bands": int(num_bands),
        "num_classes": int(num_classes),
    }


def _normalise_class_names(value: Any) -> List[str]:
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            parsed = value
        if isinstance(parsed, str):
            return [parsed]
        value = parsed
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return [str(v) for v in value]


def _ignore_label_indices(cfg_test: DictConfig, hparams: Dict[str, Any]) -> List[int]:
    """Return the label values that are ignored (dropped) during loading."""
    raw: Any = None
    if "data" in cfg_test and "ignore_label" in cfg_test.data:
        raw = cfg_test.data.get("ignore_label")
    if raw is None:
        raw = (hparams.get("data", {}) or {}).get("ignore_label")
    if raw is None:
        return []
    if isinstance(raw, str):
        return [int(x) for x in re.split(r"[,\s]+", raw.strip()) if x]
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    try:
        return [int(raw)]
    except (TypeError, ValueError):
        return []


def _class_names(cfg_test: DictConfig, hparams: Dict[str, Any], num_classes: int) -> List[str]:
    if "data" in cfg_test and "class_names" in cfg_test.data:
        names = _normalise_class_names(cfg_test.data.class_names)
    else:
        names = _normalise_class_names(hparams.get("data", {}).get("class_names", []))
    if len(names) > num_classes:
        ignore = set(_ignore_label_indices(cfg_test, hparams))
        if ignore:
            names = [n for i, n in enumerate(names) if i not in ignore]
    return names[:num_classes]


_CM_PRIORITY_ORDER = ("spruce", "pine", "deciduous")


def _cm_display_order(class_names: List[str]) -> List[int]:
    """Permutation of indices placing the priority classes first."""
    lowered = [str(n).strip().lower() for n in class_names]
    order: List[int] = []
    for want in _CM_PRIORITY_ORDER:
        for i, name in enumerate(lowered):
            if name == want and i not in order:
                order.append(i)
    order.extend(i for i in range(len(class_names)) if i not in order)
    return order


def _save_confusion_matrix(
    cm: np.ndarray,
    out_path: Path,
    *,
    normalize: bool,
    class_names: List[str],
) -> None:
    cm = np.asarray(cm)
    if len(class_names) == cm.shape[0]:
        order = _cm_display_order(class_names)
        if order != list(range(len(class_names))):
            cm = cm[np.ix_(order, order)]
            class_names = [class_names[i] for i in order]
    try:
        save_confusion_matrix(
            cm,
            str(out_path),
            normalize=normalize,
            class_names=class_names,
            ignore_labels=[],
        )
    except TypeError as ex:
        if "ignore_labels" not in str(ex):
            raise
        save_confusion_matrix(
            cm,
            str(out_path),
            normalize=normalize,
            class_names=class_names,
        )


def _safe_scene_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in str(name))


def _log_split_metrics_and_cm(
    mlflow,
    split_name: str,
    idx: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray,
    num_classes: int,
    class_names: List[str],
    out_dir: Path,
    scenes: Optional[List[dict]] = None,
) -> None:
    if len(idx) == 0:
        print(f"[infer] {split_name}: no samples, skipping metrics/cm")
        return

    y_split = y_true[idx]
    p_split = preds[idx]
    m = all_metrics(y_split, p_split, num_classes)
    metric_prefix = "" if split_name == "all" else f"{split_name}_"
    mlflow.log_metrics(
        {
            f"{metric_prefix}oa": float(m["oa"]),
            f"{metric_prefix}aa": float(m["aa"]),
            f"{metric_prefix}kappa": float(m["kappa"]),
            f"{metric_prefix}n_labelled": int(len(idx)),
        }
    )
    print(
        f"[infer] {split_name}: OA={m['oa']:.4f}  AA={m['aa']:.4f}  "
        f"kappa={m['kappa']:.4f}  (n={len(idx)})"
    )

    cm = confusion(y_split, p_split, num_classes)
    cm_counts_path = out_dir / f"confusion_matrix_{split_name}.png"
    cm_norm_path = out_dir / f"confusion_matrix_{split_name}_rownorm.png"
    _save_confusion_matrix(
        cm,
        cm_counts_path,
        normalize=False,
        class_names=class_names,
    )
    _save_confusion_matrix(
        cm,
        cm_norm_path,
        normalize=True,
        class_names=class_names,
    )
    mlflow.log_artifact(str(cm_counts_path), artifact_path=f"cm/{split_name}")
    mlflow.log_artifact(str(cm_norm_path), artifact_path=f"cm/{split_name}")

    if not scenes or len(scenes) <= 1:
        return
    idx_set = np.zeros(len(preds), dtype=bool)
    idx_set[idx] = True
    for scene in scenes:
        sname = _safe_scene_name(scene["name"])
        s, e = int(scene["sample_start"]), int(scene["sample_end"])
        if e <= s:
            continue
        scene_mask = idx_set[s:e]
        if not scene_mask.any():
            print(f"[infer] {split_name}/{sname}: no labelled samples, skipping")
            continue
        y_s = y_true[s:e][scene_mask]
        p_s = preds[s:e][scene_mask]
        ms = all_metrics(y_s, p_s, num_classes)
        mlflow.log_metrics(
            {
                f"{metric_prefix}{sname}_oa": float(ms["oa"]),
                f"{metric_prefix}{sname}_aa": float(ms["aa"]),
                f"{metric_prefix}{sname}_kappa": float(ms["kappa"]),
                f"{metric_prefix}{sname}_n_labelled": int(scene_mask.sum()),
            }
        )
        print(
            f"[infer] {split_name}/{sname}: OA={ms['oa']:.4f}  AA={ms['aa']:.4f}  "
            f"kappa={ms['kappa']:.4f}  (n={int(scene_mask.sum())})"
        )
        cm_s = confusion(y_s, p_s, num_classes)
        cm_counts_p = out_dir / f"confusion_matrix_{split_name}_{sname}.png"
        cm_norm_p = out_dir / f"confusion_matrix_{split_name}_{sname}_rownorm.png"
        _save_confusion_matrix(cm_s, cm_counts_p, normalize=False, class_names=class_names)
        _save_confusion_matrix(cm_s, cm_norm_p, normalize=True, class_names=class_names)
        mlflow.log_artifact(str(cm_counts_p), artifact_path=f"cm/{split_name}/{sname}")
        mlflow.log_artifact(str(cm_norm_p), artifact_path=f"cm/{split_name}/{sname}")


def _log_split_maps(
    mlflow,
    split_name: str,
    idx: np.ndarray,
    scenes: List[dict],
    y_true: np.ndarray,
    preds: np.ndarray,
    class_names: List[str],
    out_dir: Path,
) -> None:
    if len(idx) == 0:
        print(f"[infer] {split_name}: no samples, skipping maps")
        return

    split_preds = np.full(len(preds), -1, dtype=np.int64)
    split_preds[idx] = preds[idx]
    vis_class_names = ["background"] + class_names

    for scene in scenes:
        name = scene["name"]
        s, e = int(scene["sample_start"]), int(scene["sample_end"])
        if e <= s:
            continue
        H_s, W_s = int(scene["H"]), int(scene["W"])
        rows = np.asarray(scene["local_rows"], dtype=np.int64)
        cols = np.asarray(scene["local_cols"], dtype=np.int64)
        preds_s = split_preds[s:e]
        pred_mask = preds_s >= 0
        gt_s = y_true[s:e]

        pred_map = np.zeros((H_s, W_s), dtype=np.int64)
        gt_map = np.zeros((H_s, W_s), dtype=np.int64)
        gt_map[rows, cols] = gt_s + 1
        if pred_mask.any():
            pred_map[rows[pred_mask], cols[pred_mask]] = preds_s[pred_mask] + 1

        lat, lon = load_scene_latlon(name, H_s, W_s)
        map_path = out_dir / f"classification_map_{split_name}_{name}.png"
        save_classification_map(
            pred_map,
            str(map_path),
            gt_map=gt_map,
            class_names=vis_class_names,
            lat=lat,
            lon=lon,
        )
        mlflow.log_artifact(str(map_path), artifact_path=f"predictions/{split_name}")


def _log_prediction_maps(
    mlflow,
    scenes: List[dict],
    preds: np.ndarray,
    class_names: List[str],
    out_dir: Path,
) -> None:
    vis_class_names = ["background"] + class_names

    for scene in scenes:
        name = scene["name"]
        s, e = int(scene["sample_start"]), int(scene["sample_end"])
        if e <= s:
            continue
        H_s, W_s = int(scene["H"]), int(scene["W"])
        rows = np.asarray(scene["local_rows"], dtype=np.int64)
        cols = np.asarray(scene["local_cols"], dtype=np.int64)
        preds_s = preds[s:e]

        pred_map = np.zeros((H_s, W_s), dtype=np.int64)
        pred_map[rows, cols] = preds_s + 1

        lat, lon = load_scene_latlon(name, H_s, W_s)
        map_path = out_dir / f"classification_map_prediction_{name}.png"
        save_classification_map(
            pred_map,
            str(map_path),
            gt_map=None,
            class_names=vis_class_names,
            lat=lat,
            lon=lon,
        )
        mlflow.log_artifact(str(map_path), artifact_path="predictions")


def _apply_collapse(
    arr: np.ndarray,
    keep_individual: List[int],
    num_orig_classes: int,
) -> np.ndarray:
    """Remap class indices so all classes not in keep_individual share one index."""
    mapping = np.zeros(num_orig_classes, dtype=np.int64)
    for new_idx, orig_idx in enumerate(keep_individual):
        if 0 <= orig_idx < num_orig_classes:
            mapping[orig_idx] = new_idx + 1
    return mapping[np.clip(arr, 0, num_orig_classes - 1)]


def _log_collapsed_view(
    mlflow,
    view_name: str,
    keep_individual: List[int],
    background_label: str,
    idx: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray,
    scenes: List[dict],
    orig_class_names: List[str],
    num_orig_classes: int,
    out_dir: Path,
    show_correctness: bool = False,
    split_name: str = "all",
) -> None:
    """Generate and log a CM and prediction-vs-GT map with collapsed classes."""
    if len(idx) == 0:
        print(f"[infer] collapsed/{split_name}/{view_name}: no samples, skipping")
        return

    collapsed_preds = _apply_collapse(preds, keep_individual, num_orig_classes)
    collapsed_y = _apply_collapse(y_true, keep_individual, num_orig_classes)

    kept_names = [
        orig_class_names[i] for i in keep_individual if i < len(orig_class_names)
    ]
    collapsed_names = [background_label] + kept_names
    num_collapsed = len(collapsed_names)

    mp = "" if split_name == "all" else f"{split_name}_"
    cm_dir = (
        f"cm/collapsed_{view_name}" if split_name == "all"
        else f"cm/{split_name}/collapsed_{view_name}"
    )
    pred_dir = (
        f"predictions/collapsed_{view_name}" if split_name == "all"
        else f"predictions/{split_name}/collapsed_{view_name}"
    )
    metrics_dir = (
        f"metrics/collapsed_{view_name}" if split_name == "all"
        else f"metrics/{split_name}/collapsed_{view_name}"
    )

    y_sub = collapsed_y[idx]
    p_sub = collapsed_preds[idx]
    m = all_metrics(y_sub, p_sub, num_collapsed)
    print(
        f"[infer] collapsed/{split_name}/{view_name}: "
        f"OA={m['oa']:.4f}  AA={m['aa']:.4f}  kappa={m['kappa']:.4f}"
    )
    mlflow.log_metrics(
        {
            f"{mp}collapsed_{view_name}_oa": float(m["oa"]),
            f"{mp}collapsed_{view_name}_aa": float(m["aa"]),
            f"{mp}collapsed_{view_name}_kappa": float(m["kappa"]),
        }
    )

    cm = confusion(y_sub, p_sub, num_collapsed)
    cm_counts_path = out_dir / f"confusion_matrix_{mp}collapsed_{view_name}.png"
    cm_norm_path = out_dir / f"confusion_matrix_{mp}collapsed_{view_name}_rownorm.png"
    _save_confusion_matrix(cm, cm_counts_path, normalize=False, class_names=collapsed_names)
    _save_confusion_matrix(cm, cm_norm_path, normalize=True, class_names=collapsed_names)
    mlflow.log_artifact(str(cm_counts_path), artifact_path=cm_dir)
    mlflow.log_artifact(str(cm_norm_path), artifact_path=cm_dir)

    pca = per_class_accuracy(y_sub, p_sub, num_collapsed)
    support = np.bincount(y_sub, minlength=num_collapsed)
    recall_keys = ["bg"] + [str(i) for i in keep_individual]
    mlflow.log_metrics(
        {
            f"{mp}collapsed_{view_name}_recall_{recall_keys[k]}": float(pca[k])
            for k in range(num_collapsed)
        }
    )
    metrics_path = out_dir / f"metrics_{mp}collapsed_{view_name}.csv"
    with metrics_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "support"])
        for k in range(num_collapsed):
            w.writerow(
                [f"recall_{collapsed_names[k]}", f"{float(pca[k]):.6f}", int(support[k])]
            )
        w.writerow(["oa", f"{float(m['oa']):.6f}", int(len(y_sub))])
        w.writerow(["aa", f"{float(m['aa']):.6f}", ""])
        w.writerow(["kappa", f"{float(m['kappa']):.6f}", ""])
    mlflow.log_artifact(str(metrics_path), artifact_path=metrics_dir)

    idx_set = np.zeros(len(preds), dtype=bool)
    idx_set[idx] = True
    if scenes and len(scenes) > 1:
        for scene in scenes:
            sname = _safe_scene_name(scene["name"])
            s, e = int(scene["sample_start"]), int(scene["sample_end"])
            if e <= s:
                continue
            scene_mask = idx_set[s:e]
            if not scene_mask.any():
                continue
            y_ss = collapsed_y[s:e][scene_mask]
            p_ss = collapsed_preds[s:e][scene_mask]
            ms = all_metrics(y_ss, p_ss, num_collapsed)
            mlflow.log_metrics(
                {
                    f"{mp}collapsed_{view_name}_{sname}_oa": float(ms["oa"]),
                    f"{mp}collapsed_{view_name}_{sname}_aa": float(ms["aa"]),
                    f"{mp}collapsed_{view_name}_{sname}_kappa": float(ms["kappa"]),
                }
            )
            print(
                f"[infer] collapsed/{split_name}/{view_name}/{sname}: "
                f"OA={ms['oa']:.4f}  AA={ms['aa']:.4f}  kappa={ms['kappa']:.4f}"
            )
            cm_s = confusion(y_ss, p_ss, num_collapsed)
            cm_c_p = out_dir / f"confusion_matrix_{mp}collapsed_{view_name}_{sname}.png"
            cm_n_p = out_dir / f"confusion_matrix_{mp}collapsed_{view_name}_{sname}_rownorm.png"
            _save_confusion_matrix(cm_s, cm_c_p, normalize=False, class_names=collapsed_names)
            _save_confusion_matrix(cm_s, cm_n_p, normalize=True, class_names=collapsed_names)
            mlflow.log_artifact(str(cm_c_p), artifact_path=f"{cm_dir}/{sname}")
            mlflow.log_artifact(str(cm_n_p), artifact_path=f"{cm_dir}/{sname}")

    vis_names = ["no_data"] + collapsed_names
    for scene in scenes:
        name = scene["name"]
        s, e = int(scene["sample_start"]), int(scene["sample_end"])
        if e <= s:
            continue
        scene_mask = idx_set[s:e]
        if not scene_mask.any():
            continue
        H_s, W_s = int(scene["H"]), int(scene["W"])
        rows = np.asarray(scene["local_rows"], dtype=np.int64)[scene_mask]
        cols = np.asarray(scene["local_cols"], dtype=np.int64)[scene_mask]

        pred_map = np.zeros((H_s, W_s), dtype=np.int64)
        gt_map = np.zeros((H_s, W_s), dtype=np.int64)
        gt_map[rows, cols] = collapsed_y[s:e][scene_mask] + 1
        pred_map[rows, cols] = collapsed_preds[s:e][scene_mask] + 1

        lat, lon = load_scene_latlon(name, H_s, W_s)
        map_path = out_dir / f"classification_map_{mp}collapsed_{view_name}_{name}.png"
        save_classification_map(
            pred_map,
            str(map_path),
            gt_map=gt_map,
            class_names=vis_names,
            show_correctness=show_correctness,
            lat=lat,
            lon=lon,
        )
        mlflow.log_artifact(str(map_path), artifact_path=pred_dir)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cfg_test = load_config(args.config, overrides=args.overrides)
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as e:
        raise SystemExit(
            "mlflow is required for inference. Install it via "
            "`pip install mlflow`."
        ) from e

    mlflow.set_tracking_uri(cfg_test.infer.tracking_uri)
    client = MlflowClient(tracking_uri=cfg_test.infer.tracking_uri)

    direct_ckpt = _optional_str(cfg_test.infer.get("ckpt_path"))
    run_id = _optional_str(cfg_test.infer.get("run_id"))

    if run_id is not None:
        cfg_test = _merge_source_resolved_config(client, cfg_test)

    if direct_ckpt is not None:
        ckpt_path = str(Path(direct_ckpt).expanduser())
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(
                f"infer.ckpt_path={direct_ckpt!r} does not point to an existing file."
            )
        print(f"[infer] loading checkpoint from infer.ckpt_path: {ckpt_path}")
    else:
        ckpt_path = _resolve_checkpoint(client, cfg_test.infer)
        print(f"[infer] loading checkpoint: {ckpt_path}")

    ckpt_hparams = _checkpoint_hparams(ckpt_path)
    if run_id is not None:
        source_hparams = _merge_hparams(
            _merge_hparams(
                _config_hparams(cfg_test),
                _run_hparams(client, run_id),
            ),
            ckpt_hparams,
        )
    else:
        source_hparams = _merge_hparams(_config_hparams(cfg_test), ckpt_hparams)

    device_name = cfg_test.infer.get("device", None)
    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    init_args = _model_init_args(cfg_test, source_hparams)
    import torch as _torch
    _orig_load = _torch.load
    _torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
    try:
        model = LitSpectralFormer.load_from_checkpoint(
            ckpt_path, map_location=device, **init_args
        )
    finally:
        _torch.load = _orig_load
    model.eval()
    model.to(device)

    hparams = _merge_hparams(source_hparams, dict(model.hparams))

    labels_available = _infer_labels_path(cfg_test) is not None
    dm = None
    y_true_all: Optional[np.ndarray] = None

    if labels_available:
        with tempfile.TemporaryDirectory() as data_tmpdir:
            data_cfg = _build_infer_datamodule_cfg(
                cfg_test, hparams, Path(data_tmpdir)
            )
            dm = _build_datamodule(
                data_cfg, seed=int(hparams.get("seed", cfg_test.seed))
            )

        loaded_bands = int(dm.num_bands)
        expected_bands = int(hparams.get("num_bands", dm.num_bands))
        if loaded_bands != expected_bands:
            raise ValueError(
                f"Inference data has {loaded_bands} bands but the checkpoint "
                f"was trained on {expected_bands}-band data."
            )

        num_classes = int(hparams.get("num_classes", dm.num_classes))
        if int(dm.num_classes) != num_classes:
            raise ValueError(
                f"Inference data has {dm.num_classes} classes after train-style "
                f"loading, but the checkpoint expects {num_classes} classes."
            )

        all_coords = np.asarray(dm._all_coords, dtype=np.int64)
        all_idx = np.arange(len(dm._all_labels), dtype=np.int64)
        loader = dm._make_loader(all_idx, shuffle=False)

        scenes = list(getattr(dm, "_scenes", None) or [])
        if not scenes:
            ps = int(data_cfg.patch_size)
            H_img = dm._padded_cube.shape[0] - (ps // 2) * 2
            W_img = dm._padded_cube.shape[1] - (ps // 2) * 2
            scenes = [{
                "name": "indian_pines",
                "H": int(H_img),
                "W": int(W_img),
                "local_rows": dm._all_coords[:, 0].astype(np.int64),
                "local_cols": dm._all_coords[:, 1].astype(np.int64),
                "sample_start": 0,
                "sample_end": int(len(dm._all_labels)),
            }]
    else:
        data_cfg, padded_cube, all_coords, scenes, loaded_bands = (
            _build_unlabelled_inference_data(cfg_test, hparams)
        )
        expected_bands = int(hparams.get("num_bands", init_args["num_bands"]))
        if loaded_bands != expected_bands:
            raise ValueError(
                f"Inference data has {loaded_bands} bands but the checkpoint "
                f"was trained on {expected_bands}-band data."
            )
        num_classes = int(hparams.get("num_classes", init_args["num_classes"]))
        all_idx = np.arange(len(all_coords), dtype=np.int64)
        loader = _make_unlabelled_loader(padded_cube, all_coords, data_cfg)

    preds_chunks: List[np.ndarray] = []
    bs = int(data_cfg.batch_size)

    with torch.no_grad():
        for x, _ in loader:
            x = x.float().to(device)
            logits = model(x)
            preds_chunks.append(logits.argmax(dim=1).cpu().numpy())

    preds = np.concatenate(preds_chunks).astype(np.int64)
    if y_true_all is None and labels_available:
        y_true_all = np.asarray(dm._all_labels, dtype=np.int64)

    expected_samples = len(y_true_all) if y_true_all is not None else len(all_coords)
    if len(preds) != expected_samples:
        raise RuntimeError(
            f"Inference predictions ({len(preds)}) do not match loaded "
            f"samples ({expected_samples})."
        )

    experiment_name = _optional_str(cfg_test.infer.get("experiment_name")) or "Inference"
    run_name = _optional_str(cfg_test.infer.get("run_name"))
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as infer_run:
        mlflow.log_artifact(args.config, artifact_path="config")
        if direct_ckpt is not None:
            mlflow.log_param("ckpt_path", str(ckpt_path))
        else:
            mlflow.log_param("source_run_id", str(cfg_test.infer.run_id))
            mlflow.log_param("checkpoint", str(ckpt_path))
        cube_source = cfg_test.data_infer.get(
            "cube", cfg_test.data_infer.get("infer_dir_cube", "")
        )
        mlflow.log_param("cube", str(cube_source))
        mlflow.log_param("samples", int(len(preds)))
        mlflow.log_param("scenes", int(len(scenes)))
        mlflow.log_param("bands", int(loaded_bands))
        mlflow.log_param("batch_size", int(bs))
        mlflow.log_param("labels_available", bool(labels_available))

        prediction_payload = {
            "pred": preds,
            "coords": np.asarray(all_coords, dtype=np.int64),
        }
        if y_true_all is not None:
            prediction_payload["y_true"] = y_true_all

        output = _optional_str(cfg_test.infer.get("output"))
        if output is not None:
            out_path = Path(output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("wb") as f:
                np.savez_compressed(f, **prediction_payload)
            print(f"[infer] wrote predictions locally (not logged): {out_path}  n={len(preds)}")
        else:
            print(f"[infer] predictions not logged as artifact (n={len(preds)})")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            class_names = _class_names(cfg_test, hparams, num_classes)
            if y_true_all is None:
                _log_prediction_maps(mlflow, scenes, preds, class_names, out_dir)
                print("[infer] labels are null; skipped metrics, CM, and GT plots")
            else:
                if dm is not None and bool(cfg_test.infer.get("use_train_split", False)):
                    splits = [
                        ("train", np.asarray(dm._train_idx, dtype=np.int64)),
                        ("val", np.asarray(dm._val_idx, dtype=np.int64)),
                        ("test", np.asarray(dm._test_idx, dtype=np.int64)),
                        ("all", all_idx),
                    ]
                else:
                    splits = [("all", all_idx)]

                for split_name, split_idx in splits:
                    _log_split_metrics_and_cm(
                        mlflow,
                        split_name,
                        split_idx,
                        y_true_all,
                        preds,
                        num_classes,
                        class_names,
                        out_dir,
                        scenes=scenes,
                    )
                    _log_split_maps(
                        mlflow,
                        split_name,
                        split_idx,
                        scenes,
                        y_true_all,
                        preds,
                        class_names,
                        out_dir,
                    )

                if dm is not None and bool(cfg_test.infer.get("use_train_split", False)):
                    collapse_idx = np.asarray(dm._test_idx, dtype=np.int64)
                    collapse_split = "test"
                else:
                    collapse_idx = all_idx
                    collapse_split = "all"
                collapsed_views = list(cfg_test.infer.get("collapsed_views", []) or [])
                for view_cfg in collapsed_views:
                    view_name = str(view_cfg["name"])
                    show_correctness = bool(
                        view_cfg.get("correctness_panel", view_name == "trees_only")
                    )
                    _log_collapsed_view(
                        mlflow,
                        view_name=view_name,
                        keep_individual=list(view_cfg["keep_individual"]),
                        background_label=str(view_cfg.get("background_label", "Background")),
                        idx=collapse_idx,
                        y_true=y_true_all,
                        preds=preds,
                        scenes=scenes,
                        orig_class_names=class_names,
                        num_orig_classes=num_classes,
                        out_dir=out_dir,
                        show_correctness=show_correctness,
                        split_name=collapse_split,
                    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
