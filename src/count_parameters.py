"""Count parameters for a SpectralFormer model variant."""
from __future__ import annotations

import argparse
from typing import Iterable, Mapping, Optional

import torch.nn as nn
from omegaconf import OmegaConf

from src.models.lit_module import MODEL_REGISTRY, _build_model


DEFAULT_CFG = {
    "num_bands": 200,
    "model": {
        "name": "spectralformer_patchwise",
        "patch_size": 7,
        "num_classes": 16,
        "band_group_size": 3,
        "band_group_stride": 1,
        "embed_dim": 64,
        "depth": 5,
        "num_heads": 4,
        "mlp_ratio": 4.0,
        "dropout": 0.1,
        "attn_dropout": 0.0,
        "use_caf": True,
        "use_gse": True,
        "caf_per_channel": False,
        "use_gaussian_bias": False,
        "gaussian_init_sigma": 1.0,
        "spatial_depth": 1,
        "spatial_num_heads": None,
        "center_sigma": 1.0,
        "center_depth": None,
        "center_num_heads": None,
        "fusion": "concat",
        "trm_inner_steps": 6,
        "trm_outer_steps": 3,
        "trm_tiny_depth": None,
        "trm_detach_states": True,
        "trm_deep_supervision": True,
    },
}

MODEL_FIELDS = set(DEFAULT_CFG["model"])


def _coerce_value(value: object) -> object:
    if not isinstance(value, str):
        return value

    text = value.strip()
    lower = text.lower()
    if lower in {"none", "null", "~"}:
        return None
    if lower in {"true", "false"}:
        return lower == "true"

    try:
        return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        return text


def _set_nested(data: dict, dotted_key: str, value: object) -> None:
    node = data
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def _parse_bool(value: str) -> bool:
    text = value.strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got '{value}'.")


def _normalize_overrides(overrides: Iterable[str]) -> list[str]:
    """Allows ``embed_dim=128`` instead of ``model.embed_dim=128``."""
    normalized = []
    for override in overrides:
        key, sep, value = override.partition("=")
        if sep and key in {"bands", "num_bands"}:
            normalized.append(f"num_bands={value}")
        elif sep and "." not in key and key in MODEL_FIELDS:
            normalized.append(f"model.{key}={value}")
        else:
            normalized.append(override)
    return normalized


def _optional_override(key: str, value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    return f"{key}={text}"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Instantiate a configured model and print its parameter count."
    )
    p.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    p.add_argument(
        "--model",
        dest="model_name",
        choices=sorted(MODEL_REGISTRY),
        help="Model variant name.",
    )
    p.add_argument("--bands", "--num-bands", dest="num_bands", type=int)
    p.add_argument("--num-classes", type=int)
    p.add_argument("--patch-size", type=int)
    p.add_argument("--embed-dim", type=int)
    p.add_argument("--depth", type=int)
    p.add_argument("--num-heads", type=int)
    p.add_argument("--mlp-ratio", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--attn-dropout", type=float)
    p.add_argument("--band-group-size", type=int)
    p.add_argument("--band-group-stride", type=int)
    p.add_argument("--use-gse", type=_parse_bool)
    p.add_argument("--use-caf", type=_parse_bool)
    p.add_argument("--caf-per-channel", type=_parse_bool)
    p.add_argument("--use-gaussian-bias", type=_parse_bool)
    p.add_argument("--gaussian-init-sigma", type=float)
    p.add_argument("--details", action="store_true", help="Show top-level module counts.")
    p.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf overrides, e.g. model.embed_dim=128 or embed_dim=128.",
    )
    return p.parse_args(argv)


def load_config(args: argparse.Namespace):
    cfg = OmegaConf.load(args.config) if args.config else OmegaConf.create(DEFAULT_CFG)

    cli_overrides = [
        _optional_override("model.name", args.model_name),
        _optional_override("num_bands", args.num_bands),
        _optional_override("model.num_classes", args.num_classes),
        _optional_override("model.patch_size", args.patch_size),
        _optional_override("model.embed_dim", args.embed_dim),
        _optional_override("model.depth", args.depth),
        _optional_override("model.num_heads", args.num_heads),
        _optional_override("model.mlp_ratio", args.mlp_ratio),
        _optional_override("model.dropout", args.dropout),
        _optional_override("model.attn_dropout", args.attn_dropout),
        _optional_override("model.band_group_size", args.band_group_size),
        _optional_override("model.band_group_stride", args.band_group_stride),
        _optional_override("model.use_gse", args.use_gse),
        _optional_override("model.use_caf", args.use_caf),
        _optional_override("model.caf_per_channel", args.caf_per_channel),
        _optional_override("model.use_gaussian_bias", args.use_gaussian_bias),
        _optional_override("model.gaussian_init_sigma", args.gaussian_init_sigma),
    ]
    cli_overrides = [item for item in cli_overrides if item is not None]
    user_overrides = _normalize_overrides(args.overrides)

    if cli_overrides or user_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli_overrides + user_overrides))

    if OmegaConf.select(cfg, "model.patch_size", default=None) is None:
        patch_size = OmegaConf.select(cfg, "data.patch_size", default=7)
        cfg.model.patch_size = int(patch_size)

    return cfg


def config_from_flat_params(params: Mapping[str, object]):
    """Builds a model-counting config from MLflow's flat param files."""
    data = {}
    model_has_patch_size = "model.patch_size" in params

    for key, value in params.items():
        parsed = _coerce_value(value)
        if key.startswith("model."):
            _set_nested(data, key, parsed)
        elif key == "data.patch_size" and not model_has_patch_size:
            _set_nested(data, "model.patch_size", parsed)

    if "num_bands" in params:
        _set_nested(data, "num_bands", _coerce_value(params["num_bands"]))
    if "num_classes" in params:
        _set_nested(data, "model.num_classes", _coerce_value(params["num_classes"]))

    return OmegaConf.merge(OmegaConf.create(DEFAULT_CFG), OmegaConf.create(data))


def _count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _count_buffers(model: nn.Module) -> int:
    return sum(b.numel() for b in model.buffers())


def count_from_config(cfg) -> dict[str, int]:
    num_bands = int(
        OmegaConf.select(
            cfg,
            "num_bands",
            default=OmegaConf.select(cfg, "model.bands", default=200),
        )
    )
    num_classes = int(OmegaConf.select(cfg, "model.num_classes", default=16))
    if num_classes <= 0:
        raise ValueError(
            "model.num_classes is 0 or missing an explicit class count."
        )

    model = _build_model(
        model_cfg=cfg.model,
        num_bands=num_bands,
        num_classes=num_classes,
    )
    total, trainable = _count_parameters(model)
    buffers = _count_buffers(model)
    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": total - trainable,
        "buffers": buffers,
    }


def count_from_flat_params(params: Mapping[str, object]) -> dict[str, int]:
    """Counts parameters from MLflow flat params such as ``model.embed_dim``."""
    return count_from_config(config_from_flat_params(params))


def _print_module_details(model: nn.Module) -> None:
    rows = []
    child_param_ids = set()
    for name, child in model.named_children():
        params = sum(p.numel() for p in child.parameters())
        trainable = sum(p.numel() for p in child.parameters() if p.requires_grad)
        rows.append((name, params, trainable))
        child_param_ids.update(id(p) for p in child.parameters())

    direct_params = [
        p for p in model.parameters(recurse=False) if id(p) not in child_param_ids
    ]
    if direct_params:
        params = sum(p.numel() for p in direct_params)
        trainable = sum(p.numel() for p in direct_params if p.requires_grad)
        rows.insert(0, ("(root)", params, trainable))

    if not rows:
        return

    print("\nTop-level modules:")
    width = max(len(name) for name, _, _ in rows)
    for name, params, trainable in rows:
        print(f"  {name:<{width}}  total={params:,}  trainable={trainable:,}")


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args)

    num_bands = int(
        OmegaConf.select(
            cfg,
            "num_bands",
            default=OmegaConf.select(cfg, "model.bands", default=200),
        )
    )
    num_classes = int(OmegaConf.select(cfg, "model.num_classes", default=16))
    if num_classes <= 0:
        raise SystemExit(
            "model.num_classes is 0 or missing an explicit class count. "
            "Pass --num-classes N so the classification head is counted correctly."
        )
    counts = count_from_config(cfg)
    model_cfg = cfg.model

    print(f"Model: {model_cfg.name}")
    print(f"Input bands: {num_bands}")
    print(f"Classes: {num_classes}")
    print(f"Patch size: {model_cfg.patch_size}")
    print("\nParameters:")
    print(f"  total:         {counts['total']:,}")
    print(f"  trainable:     {counts['trainable']:,}")
    print(f"  non-trainable: {counts['non_trainable']:,}")
    print(f"  buffers:       {counts['buffers']:,}")

    if args.details:
        model = _build_model(
            model_cfg=model_cfg,
            num_bands=num_bands,
            num_classes=num_classes,
        )
        _print_module_details(model)


if __name__ == "__main__":
    main()
