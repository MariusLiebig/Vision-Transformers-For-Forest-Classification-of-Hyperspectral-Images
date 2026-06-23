# ViT_IP — SpectralFormer Hyperspectral Image Classification

PyTorch Lightning implementation of SpectralFormer-family models for pixel-
and patch-wise classification of hyperspectral images, with experiment
tracking via MLflow. Three datasets are supported out of the box:

* **IP** — Indian Pines (`.mat` cube + ground truth)
* **Drone** — drone-acquired hyperspectral cubes (`.npy` cubes + labels)
* **Hypso** — HYPSO satellite cubes with soft (fractional) labels (`.npy`)

The repo also ships a **labeling pipeline** under [labeling/](labeling/) for
producing the Drone and HYPSO label maps used above — an interactive painting
tool for Drone scenes and a forest/land-cover soft-label generator for HYPSO.
See [Labeling pipeline](#labeling-pipeline) below.

> **Model naming note:** the model names used in this repo (via `model.name`)
> do **not** match the names used in the master's thesis. See
> [Model naming](#model-naming-thesis-vs-code) for the mapping.

Each dataset has its own config file at the repo root: [config_IP.yaml](config_IP.yaml),
[config_Drone.yaml](config_Drone.yaml), [config_Hypso.yaml](config_Hypso.yaml)
(plus [config_Drone_soft.yaml](config_Drone_soft.yaml) for soft-labelled Drone
data).

## Setup

Install dependencies from [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the `torch` version but not the CPU/CUDA build — `pip`
will default to a CPU wheel. If you need a CUDA build, install `torch`
separately first following the
[PyTorch install instructions](https://pytorch.org/get-started/locally/),
then run the command above (pip will leave the already-installed `torch`
alone as long as the version matches).

All commands below are run from the repository root.

## Data layout

Each config points at the data through `data.train_val_dir_cube` /
`data.train_val_dir_labels` (Drone, Hypso) or `data.image_path` / `data.gt_path`
(IP). The paths in the checked-in configs are examples — point them at your
own data before training.

### Indian Pines (`config_IP.yaml`)

A single `.mat` cube and a single `.mat` ground-truth file:

```yaml
data:
  image_path: /path/to/Indian_pines_corrected.mat
  gt_path: /path/to/Indian_pines_gt.mat
  image_key: indian_pines_corrected
  gt_key: indian_pines_gt
```

### Drone (`config_Drone.yaml`)

A directory of `.npy` cubes (`H, W, B`) and a matching directory of `.npy`
label maps (`H, W`), one pair per scene. Files are paired by stripping common
tokens (`cube`, `label`, `gt`, …) from filenames, so `scene1_cube.npy` pairs
with `scene1_labels.npy`:

```yaml
data:
  train_val_dir_cube: ../Drone/cube
  train_val_dir_labels: ../Drone/labels
```

i.e. by default the repo expects a sibling `Drone/` folder next to this repo
(`../Drone/cube/*.npy`, `../Drone/labels/*.npy`).

### Hypso (`config_Hypso.yaml`)

Same `.npy` cube/label directory structure as Drone, but labels are soft
(fractional class-mass) arrays and splitting is scene-aware
(`split.mode: leave_cubes_out`, holding whole cubes out for test/val):

```yaml
data:
  train_val_dir_cube: /path/to/cube_copy/
  train_val_dir_labels: /path/to/labels_fixed/
```

## Training

Training is launched via `src/train.py`, passing the dataset's config file.
Any config value can be overridden on the command line with dotted
`key=value` overrides (OmegaConf dotlist syntax).

```bash
# Indian Pines
python -m src.train --config config_IP.yaml

# Drone
python -m src.train --config config_Drone.yaml

# Hypso
python -m src.train --config config_Hypso.yaml

# Drone with soft labels
python -m src.train --config config_Drone_soft.yaml
```

Override examples:

```bash
python -m src.train --config config_IP.yaml model.name=spectralformer_trm trainer.max_epochs=100
```

The model variant is selected via `model.name`; see `MODEL_REGISTRY` in
[src/models/lit_module.py](src/models/lit_module.py) for all available names
(e.g. `spectralformer`, `spectralformer_patchwise`,
`spectralformer_patchwise_v3`, `spectralformer_qxx`, `spectralformer_trm`,
`spectralformer_trm_qxx`, ...).

### Model naming (thesis vs. code)

The model names used in the code (the `model.name` values above) do **not**
match the names used in the master's thesis. The mapping is:

| Thesis name              | `model.name` in this repo       |
| ------------------------ | ------------------------------- |
| SpatialSpectralFormer    | `spectralformer_patchwise`      |
| Gaussian-Reduction model | `spectralformer_patchwise_v3`   |

The **QXX** and **TRM** models (and their variants) use the same names in the
thesis and in the code — e.g. `spectralformer_qxx`, `spectralformer_trm`,
`spectralformer_trm_qxx`, and their `_average` / `_reduction` variants.

The **Gaussian bias** in the attention head is toggled from the config files
rather than by picking a separate model — set `model.use_gaussian_bias: true`
(and tune `model.gaussian_init_sigma`) on any of the above models to enable it.

[src/models/spectralformer.py](src/models/spectralformer.py) contains
additional models that were **not** used or described in the thesis; they were
tested but did not produce results worth reporting.

### Cross-validation

Set `cross_validation.enabled: true` (or `data.split.mode` to a k-fold mode)
to run stratified or spatial k-fold CV instead of a single train/val/test run;
set `cross_validation.mode: loco` for leave-one-cube-out CV (Hypso/Drone,
scene-based). Both run the same `src.train` entry point and log one MLflow run
per fold plus a summary run with mean/std metrics.

## Inference

Inference loads a trained checkpoint from an MLflow run (or a direct `.ckpt`
path) and runs it over new data, via `src/infer.py`:

```bash
python -m src.infer --config config_IP.yaml
```

Key fields under `infer:` in the config:

* `run_id` — the MLflow run id to load the checkpoint and training config from
  (the training run's `resolved_config.yaml` artifact is merged in
  automatically unless `infer.use_resolved_config: false`).
* `checkpoint` — optional explicit checkpoint artifact path/filename; if
  `null`, the best (or last) `.ckpt` from the run is picked automatically.
* `ckpt_path` — set this instead of `run_id`/`checkpoint` to load a local
  `.ckpt` file directly, bypassing MLflow lookup.
* `tracking_uri`, `experiment_name`, `run_name` — where the **inference** run
  itself gets logged (separate from the training experiment).

The data to run inference on is configured under `data_infer:`:

```yaml
data_infer:
  module: drone           # indian_pines / drone / soft_hypso
  cube: ../Drone/cube      # or a single file for unlabelled inference
  labels: ../Drone/labels  # omit for unlabelled inference (predictions only)
```

If `data_infer.labels` is omitted, inference runs in unlabelled mode (no
metrics/confusion matrices — just predicted classification maps). Override on
the command line the same way as training, e.g.:

```bash
python -m src.infer --config config_Drone.yaml infer.run_id=<mlflow_run_id> data_infer.cube=/path/to/new_cube
```

Each inference run logs OA/AA/Kappa, confusion matrices, and classification
maps (predictions vs. ground truth) back to MLflow as metrics/artifacts.

## MLflow

All training and inference runs log to MLflow under `mlflow.tracking_uri`
(training) / `infer.tracking_uri` (inference) in each config — by default
`./mlruns`, a local file store created relative to wherever you launch the
command from.

To browse runs, metrics, and logged artifacts (resolved configs, parameter
tables, confusion matrices, classification maps) in the MLflow UI:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open `http://localhost:5000`. Each run is grouped under
`mlflow.experiment_name` (training) / `infer.experiment_name` (inference) from
the config, with the `run_name` as the run's display name.

To point a run at a shared/remote tracking server instead of the local file
store, set `mlflow.tracking_uri` (and `infer.tracking_uri`) to that server's
URL, e.g. `http://my-mlflow-server:5000`.

## Labeling pipeline

The label maps that feed the Drone and HYPSO datasets are produced by the tools
under [labeling/](labeling/).

### Drone — interactive painting tool

[labeling/Drone/label_tool.py](labeling/Drone/label_tool.py) is an interactive
pixel-labeling tool for a raw HSI cube. It opens a matplotlib window (served in
the browser via WebAgg) where you paint class labels onto a scene by
clicking/dragging:

* Switch the background between a CIR false-colour composite, NDVI, and a
  single grayscale band.
* Pick a class from the radio buttons (agriculture, vegetation, water, road,
  pine, deciduous, spruce, marsh, logging field; class `0` is *unlabeled*).
* Left-click to paint, right-click to erase.

Labels are written to the output directory as a `uint8` `.npy` array
(`0 = unlabeled`), a transparent overlay PNG, and a JSON legend — on *Save* and
automatically when the window is closed. Defaults can be overridden via CLI
flags:

```bash
python labeling/Drone/label_tool.py --hdr /path/to/scene.hdr --band 145 \
    --rows 28000 28745 --out-dir labels_out
```

### HYPSO — soft-label generator

[labeling/HYPSO/get_labels.py](labeling/HYPSO/get_labels.py) generates a
per-pixel **soft-label** tensor for a single HYPSO-1 scene by combining the
NIBIO SR16 forest rasters, the AR50 land-cover layer, and the HYPSO cloud mask.
The output is a soft-label tensor of shape `(H, W, 11)` whose channels are
fractional class masses (spruce, pine, deciduous, water, cloud, city,
agriculture, other vegetation, marsh, glacier, unclassified):

```bash
python labeling/HYPSO/get_labels.py --scene_name <folder/scene_id>
```

## Other utilities

* `python -m src.count_parameters --config <config>` — print total/trainable
  parameter counts for the model configured in a YAML file (or pass
  `--model`/`--bands`/`--num-classes`/... directly).
* `python -m src.tune --config <config>` — hyperparameter tuning entry point
  ([src/tune.py](src/tune.py)).
