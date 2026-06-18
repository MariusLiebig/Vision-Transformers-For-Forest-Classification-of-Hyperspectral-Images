"""Optuna hyperparameter tuning wrapper for ``src.train``."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from omegaconf import DictConfig, OmegaConf


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune SpectralFormer hyperparameters.")
    p.add_argument("--config", required=True, help="Path to tuning YAML.")
    p.add_argument("--n-trials", type=int, default=None, help="Override study.n_trials.")
    p.add_argument("--study-name", default=None, help="Override study.name.")
    p.add_argument("--storage", default=None, help="Override study.storage.")
    p.add_argument("--metric", default=None, help="Override study.metric.")
    p.add_argument("--dry-run", action="store_true", help="Print one sampled command and exit.")
    return p.parse_args(argv)


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() in {"none", "null"} else text


def _to_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _format_override(key: str, value: Any) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif value is None:
        text = "null"
    else:
        text = str(value)
    return f"{key}={text}"


def _flatten_overrides(overrides: DictConfig | Dict[str, Any]) -> List[str]:
    plain = _to_plain(overrides) or {}
    return [_format_override(str(k), v) for k, v in plain.items()]


def _load_cfg(path: str, args: argparse.Namespace) -> DictConfig:
    cfg = OmegaConf.load(path)
    if args.n_trials is not None:
        cfg.study.n_trials = int(args.n_trials)
    if args.study_name is not None:
        cfg.study.name = args.study_name
    if args.storage is not None:
        cfg.study.storage = args.storage
    if args.metric is not None:
        cfg.study.metric = args.metric
    return cfg


def _suggest_value(trial, name: str, spec: Dict[str, Any]) -> Any:
    kind = str(spec.get("type", "categorical")).lower()
    if kind == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
    if kind == "int":
        return trial.suggest_int(
            name,
            int(spec["low"]),
            int(spec["high"]),
            step=int(spec.get("step", 1)),
            log=bool(spec.get("log", False)),
        )
    if kind == "float":
        return trial.suggest_float(
            name,
            float(spec["low"]),
            float(spec["high"]),
            step=spec.get("step", None),
            log=bool(spec.get("log", False)),
        )
    raise ValueError(f"Unknown search-space type for {name}: {kind!r}")


def _trial_params(trial, search_space: DictConfig) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for name, spec in _to_plain(search_space).items():
        params[str(name)] = _suggest_value(trial, str(name), spec)
    return params


def _run_train(
    base_config: Path,
    overrides: Iterable[str],
    *,
    cwd: Path,
) -> None:
    cmd = [sys.executable, "-m", "src.train", "--config", str(base_config), *overrides]
    print("[tune] running:", " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Training command failed with exit code {result.returncode}.")


def _mlflow_client(tracking_uri: str):
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as ex:
        raise SystemExit("mlflow is required. Install requirements.txt first.") from ex
    return MlflowClient(tracking_uri=tracking_uri)


def _experiment_name(base_cfg: DictConfig, tune_cfg: DictConfig) -> str:
    configured = _optional_str(tune_cfg.study.get("mlflow_experiment_name", None))
    if configured is not None:
        return configured
    return f"{base_cfg.mlflow.experiment_name}_tuning"


def _latest_run_metric(
    client,
    experiment_name: str,
    run_name: str,
    metric_name: str,
) -> float:
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"MLflow experiment not found: {experiment_name}")

    filter_string = f"tags.mlflow.runName = '{run_name}'"
    for _ in range(10):
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string=filter_string,
            order_by=["attribute.start_time DESC"],
            max_results=1,
        )
        if runs:
            run = client.get_run(runs[0].info.run_id)
            if metric_name in run.data.metrics:
                return float(run.data.metrics[metric_name])
        time.sleep(0.5)

    raise RuntimeError(
        f"Metric {metric_name!r} not found for MLflow run {run_name!r} "
        f"in experiment {experiment_name!r}."
    )


def _base_overrides(
    tune_cfg: DictConfig,
    base_cfg: DictConfig,
    run_name: str,
) -> List[str]:
    exp_name = _experiment_name(base_cfg, tune_cfg)
    overrides = _flatten_overrides(tune_cfg.get("fixed_overrides", {}))
    overrides.extend(
        [
            _format_override("mlflow.experiment_name", exp_name),
            _format_override("mlflow.run_name", run_name),
        ]
    )
    return overrides


def _objective_factory(tune_cfg: DictConfig, base_cfg: DictConfig, base_config: Path, cwd: Path):
    metric = str(tune_cfg.study.metric)
    client = _mlflow_client(str(base_cfg.mlflow.tracking_uri))
    exp_name = _experiment_name(base_cfg, tune_cfg)
    study_name = str(tune_cfg.study.name)

    def objective(trial) -> float:
        sampled = _trial_params(trial, tune_cfg.search_space)
        run_name = f"{study_name}_trial_{trial.number:04d}"
        overrides = _base_overrides(tune_cfg, base_cfg, run_name)
        overrides.extend(_format_override(k, v) for k, v in sampled.items())
        overrides.append(_format_override("tuning.trial_number", int(trial.number)))

        _run_train(base_config, overrides, cwd=cwd)
        value = _latest_run_metric(client, exp_name, run_name, metric)
        print(f"[tune] trial {trial.number} {metric}={value:.6f}", flush=True)
        return value

    return objective


def _complete_trials(study, direction: str):
    try:
        import optuna
    except ImportError as ex:
        raise SystemExit("optuna is required. Install with `pip install optuna`.") from ex

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    reverse = direction.lower() == "maximize"
    return sorted(complete, key=lambda t: t.value, reverse=reverse)


def _evaluate_top_seeds(
    study,
    tune_cfg: DictConfig,
    base_cfg: DictConfig,
    base_config: Path,
    cwd: Path,
) -> None:
    top_k = int(tune_cfg.study.get("top_k", 0) or 0)
    seeds = list(_to_plain(tune_cfg.study.get("seed_repeats", [])) or [])
    if top_k <= 0 or not seeds:
        return

    metric = str(tune_cfg.study.metric)
    client = _mlflow_client(str(base_cfg.mlflow.tracking_uri))
    exp_name = _experiment_name(base_cfg, tune_cfg)
    study_name = str(tune_cfg.study.name)
    rows = []

    for rank, trial in enumerate(_complete_trials(study, str(tune_cfg.study.direction))[:top_k], start=1):
        values = []
        for seed in seeds:
            run_name = f"{study_name}_top{rank:02d}_trial{trial.number:04d}_seed{seed}"
            overrides = _base_overrides(tune_cfg, base_cfg, run_name)
            overrides.extend(_format_override(k, v) for k, v in trial.params.items())
            overrides.append(_format_override("seed", int(seed)))
            overrides.append(_format_override("tuning.source_trial", int(trial.number)))
            overrides.append(_format_override("tuning.top_rank", int(rank)))
            _run_train(base_config, overrides, cwd=cwd)
            values.append(_latest_run_metric(client, exp_name, run_name, metric))

        row = {
            "rank": rank,
            "trial_number": trial.number,
            "params": dict(trial.params),
            "metric": metric,
            "values": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
        rows.append(row)
        print(
            f"[tune] top {rank} trial {trial.number}: "
            f"mean_{metric}={row['mean']:.6f} std={row['std']:.6f}",
            flush=True,
        )

    out_path = cwd / f"{study_name}_seed_repeats.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[tune] wrote seed-repeat summary: {out_path}", flush=True)


def _run_final_retrain(
    study,
    tune_cfg: DictConfig,
    base_cfg: DictConfig,
    base_config: Path,
    cwd: Path,
) -> None:
    """Retrain top-K trials and report test_oa."""
    if not bool(tune_cfg.study.get("run_final_retrain", False)):
        return

    top_k = int(tune_cfg.study.get("final_retrain_top_k", 1))
    seeds = list(_to_plain(tune_cfg.study.get("final_retrain_seeds", [42])) or [42])
    client = _mlflow_client(str(base_cfg.mlflow.tracking_uri))
    exp_name = _experiment_name(base_cfg, tune_cfg)
    study_name = str(tune_cfg.study.name)
    rows = []

    for rank, trial in enumerate(
        _complete_trials(study, str(tune_cfg.study.direction))[:top_k], start=1
    ):
        values = []
        for seed in seeds:
            run_name = f"{study_name}_retrain_top{rank:02d}_trial{trial.number:04d}_seed{seed}"
            overrides = _base_overrides(tune_cfg, base_cfg, run_name)
            overrides.extend(_format_override(k, v) for k, v in trial.params.items())
            overrides.append(_format_override("data.split.val_ratio", 0.0))
            overrides.append(_format_override("trainer.early_stopping_patience", 0))
            overrides.append(_format_override("trainer.test_every_epoch", False))
            overrides.append(_format_override("seed", int(seed)))
            overrides.append(_format_override("tuning.source_trial", int(trial.number)))
            overrides.append(_format_override("tuning.top_rank", int(rank)))
            _run_train(base_config, overrides, cwd=cwd)
            values.append(_latest_run_metric(client, exp_name, run_name, "test_oa"))

        row = {
            "rank": rank,
            "trial_number": trial.number,
            "params": dict(trial.params),
            "metric": "test_oa",
            "values": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
        rows.append(row)
        print(
            f"[tune] final retrain top {rank} trial {trial.number}: "
            f"mean_test_oa={row['mean']:.6f} std={row['std']:.6f}",
            flush=True,
        )

    out_path = cwd / f"{study_name}_final_retrain.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[tune] wrote final retrain summary: {out_path}", flush=True)


def _run_final_cv(
    study,
    tune_cfg: DictConfig,
    base_cfg: DictConfig,
    base_config: Path,
    cwd: Path,
) -> None:
    if not bool(tune_cfg.study.get("run_final_cv", False)):
        return
    best = _complete_trials(study, str(tune_cfg.study.direction))[0]
    run_name = f"{tune_cfg.study.name}_final_cv_trial_{best.number:04d}"
    overrides = _base_overrides(tune_cfg, base_cfg, run_name)
    overrides.extend(_format_override(k, v) for k, v in best.params.items())
    overrides.extend(
        [
            _format_override("cross_validation.enabled", True),
            _format_override("cross_validation.n_folds", int(tune_cfg.study.final_cv_folds)),
            _format_override("tuning.final_cv_source_trial", int(best.number)),
        ]
    )
    _run_train(base_config, overrides, cwd=cwd)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    tune_cfg = _load_cfg(args.config, args)
    cwd = Path.cwd()
    base_config = Path(str(tune_cfg.base_config)).expanduser()
    if not base_config.is_absolute():
        base_config = cwd / base_config
    base_cfg = OmegaConf.load(base_config)

    try:
        import optuna
    except ImportError as ex:
        raise SystemExit("optuna is required. Install with `pip install optuna`.") from ex

    study = optuna.create_study(
        study_name=str(tune_cfg.study.name),
        storage=_optional_str(tune_cfg.study.get("storage", None)),
        direction=str(tune_cfg.study.direction),
        load_if_exists=True,
    )

    if args.dry_run:
        trial = study.ask()
        sampled = _trial_params(trial, tune_cfg.search_space)
        run_name = f"{tune_cfg.study.name}_trial_{trial.number:04d}"
        overrides = _base_overrides(tune_cfg, base_cfg, run_name)
        overrides.extend(_format_override(k, v) for k, v in sampled.items())
        print(" ".join([sys.executable, "-m", "src.train", "--config", str(base_config), *overrides]))
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        return 0

    study.optimize(
        _objective_factory(tune_cfg, base_cfg, base_config, cwd),
        n_trials=int(tune_cfg.study.n_trials),
        timeout=(
            None
            if tune_cfg.study.get("timeout", None) is None
            else int(tune_cfg.study.timeout)
        ),
    )

    print("[tune] best value:", study.best_value, flush=True)
    print("[tune] best params:", study.best_params, flush=True)
    _evaluate_top_seeds(study, tune_cfg, base_cfg, base_config, cwd)
    _run_final_cv(study, tune_cfg, base_cfg, base_config, cwd)
    _run_final_retrain(study, tune_cfg, base_cfg, base_config, cwd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
