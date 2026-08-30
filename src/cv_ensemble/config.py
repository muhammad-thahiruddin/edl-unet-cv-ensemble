"""Config loading -- the single source of truth (refactor plan §4.1, §6).

YAML configs under configs/ are organised in readable groups (model:,
loss:, training:, data:, ...). This loader resolves `extends:` (one
level, for the ablation configs that inherit from base.yaml), resolves
"${dotted.path}" placeholders, and then FLATTENS everything into a plain
dict with the same key names the original notebook's `CFG` dict used
(encoder_name, img_size, n_folds, kl_anneal_epochs, ...).

Keeping the flattened, flat-dict shape at runtime is a deliberate choice:
every ported function from the notebook (dataset.py, models, losses,
training, inference, evaluation) still does `cfg["img_size"]` etc, so the
regression risk of the refactor is minimised -- only *how config is
produced* changes, not how the rest of the pipeline consumes it.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge `override` into `base` (override wins), recursively for dicts."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _get_dotted(d: dict, dotted_key: str) -> Any:
    node: Any = d
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Cannot resolve '${{{dotted_key}}}': no such key in config")
        node = node[part]
    return node


def _resolve_vars(node: Any, root: dict) -> Any:
    """Recursively substitute '${a.b.c}' placeholders with values from root."""
    if isinstance(node, str):
        match = _VAR_PATTERN.fullmatch(node.strip())
        if match:
            # Whole-string placeholder -> substitute with the resolved value
            # (may itself be non-string, e.g. a nested dict/list).
            return _resolve_vars(_get_dotted(root, match.group(1)), root)
        # Inline placeholder(s) inside a longer string -> string-substitute.
        def _sub(m: "re.Match[str]") -> str:
            return str(_resolve_vars(_get_dotted(root, m.group(1)), root))
        return _VAR_PATTERN.sub(_sub, node)
    if isinstance(node, dict):
        return {k: _resolve_vars(v, root) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_vars(v, root) for v in node]
    return node


def _flatten(nested: dict) -> dict:
    """Flatten the readable YAML groups into the flat CFG-style dict."""
    flat: dict[str, Any] = {"run_name": nested.get("run_name", "run")}

    model = nested.get("model", {})
    flat.update({
        "encoder_name": model.get("encoder_name"),
        "encoder_weights": model.get("encoder_weights"),
        "in_channels": model.get("in_channels"),
        "num_classes": model.get("num_classes"),
        "img_size": model.get("img_size"),
        "edl_activation": model.get("edl_activation", "softplus"),
        "architecture": model.get("architecture", "edl_unet"),
    })

    loss = nested.get("loss", {})
    flat.update({
        "dice_weight": loss.get("dice_weight", 1.0),
        "digamma_weight": loss.get("digamma_weight", 1.0),
        "kl_weight": loss.get("kl_weight", 1.0),
        "kl_anneal_epochs": loss.get("kl_anneal_epochs", 10),
        "bce_weight": loss.get("bce_weight", 1.0),  # only used by baseline_unet
    })

    training = nested.get("training", {})
    flat.update({
        "n_folds": training.get("n_folds"),
        "batch_size": training.get("batch_size"),
        "epochs": training.get("epochs"),
        "lr": training.get("lr"),
        "weight_decay": training.get("weight_decay"),
        "scheduler": training.get("scheduler"),
        "early_stop_patience": training.get("early_stop_patience"),
        "early_stop_min_delta": training.get("early_stop_min_delta", 1e-4),
        "num_workers": training.get("num_workers", 0),
        "seed": training.get("seed", 42),
    })

    data = nested.get("data", {})
    flat.update({
        "data_root": data.get("data_root"),
        "train_img_dir": data.get("train_img_dir"),
        "train_mask_dir": data.get("train_mask_dir"),
        "test_img_dir": data.get("test_img_dir"),
        "test_mask_dir": data.get("test_mask_dir"),
        "ood_data_dir": data.get("ood_data_dir"),
        "exclude_tumor_types": data.get("exclude_tumor_types", []),
    })

    paths = nested.get("paths", {})
    flat["save_dir"] = paths.get("save_dir")

    inference = nested.get("inference", {})
    flat["infer_mode"] = inference.get("infer_mode", "ensemble")

    ev = nested.get("evaluation", {})
    flat.update({
        "ood_noise_levels": ev.get("ood_noise_levels", [0.05, 0.10, 0.20, 0.50]),
        "rejection_thresholds": ev.get(
            "rejection_thresholds", [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        ),
        "calibration_n_bins": ev.get("calibration_n_bins", 15),
        "bootstrap_n_iter": ev.get("bootstrap_n_iter", 10000),
        "bootstrap_seed": ev.get("bootstrap_seed", 42),
        "boundary_band_px": ev.get("boundary_band_px", 5),
    })

    return flat


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolve `extends:`, resolve variables, flatten.

    Returns a flat dict compatible with every ported function that expects
    the old notebook's `CFG` shape.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if "extends" in raw:
        parent_path = path.parent / raw["extends"]
        with open(parent_path, "r", encoding="utf-8") as f:
            parent_raw = yaml.safe_load(f)
        nested = _deep_merge(parent_raw, raw)
    else:
        nested = raw

    resolved = _resolve_vars(nested, nested)
    return _flatten(resolved)


def cap_config_for_debug(
    cfg: dict, max_n_folds: int = 2, max_epochs: int = 2,
    max_patience: int = 1, suffix: str = "_smoke",
) -> dict:
    """Return a COPY of `cfg` capped for a fast --debug-subset smoke test.

    Deterministic function of `cfg` alone (no randomness) -- this matters
    because `scripts/train_cv.py` and `scripts/evaluate_all.py` each call
    this independently on the same base config, and both need to land on
    the exact same `run_name`/`save_dir` so evaluate_all.py finds the
    checkpoints train_cv.py wrote.

    - n_folds, epochs, early_stop_patience, cross_plane_n_folds: capped
      (never raised) so a full-scale config still runs in ~seconds.
    - run_name gets `suffix` appended and save_dir is updated to match, so
      a smoke run's outputs never overwrite (or get confused with) a real
      full-dataset run's outputs in the same outputs/runs/ tree.
    """
    cfg = dict(cfg)
    old_run_name = cfg["run_name"]

    cfg["n_folds"] = min(cfg["n_folds"], max_n_folds)
    cfg["epochs"] = min(cfg["epochs"], max_epochs)
    cfg["early_stop_patience"] = min(cfg["early_stop_patience"], max_patience)
    cfg["cross_plane_n_folds"] = min(cfg.get("cross_plane_n_folds", 3), max_n_folds)

    cfg["run_name"] = old_run_name + suffix
    cfg["save_dir"] = cfg["save_dir"].replace(old_run_name, cfg["run_name"])

    return cfg
