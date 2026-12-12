"""Hierarchical YAML configuration loader, strict validator, and manifest writer (R19)."""
from __future__ import annotations

import copy
import datetime as dt
import subprocess
from pathlib import Path
from typing import Any

import torch
import yaml

from brain_uq.utils.io import atomic_write_json

ALLOWED_ARCHITECTURES = {"edl_unet", "softmax_unet", "mc_dropout_unet"}
ALLOWED_LOSSES = {"edl", "tbrats", "devis_cup", "dice_ce"}
ALLOWED_ANNEAL_MODES = {"linear", "none"}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_placeholders(obj: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_placeholders(v, ctx) for v in obj]
    if isinstance(obj, str) and "{" in obj and "}" in obj:
        try:
            return obj.format(**ctx)
        except (KeyError, ValueError):
            return obj
    return obj


def _apply_dot_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for key, val in overrides.items():
        parts = key.split(".")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = val
    return out


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
    validate: bool = True,
    _resolve: bool = True,
) -> dict[str, Any]:
    """Load YAML config with recursive `extends:` inheritance and `{run_name}` resolution."""
    cfg_path = Path(path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    extends = raw.get("extends")
    if extends:
        parent_path = (cfg_path.parent / extends).resolve()
        parent_cfg = load_config(parent_path, validate=False, _resolve=False)
        merged = _deep_merge(parent_cfg, raw)
    else:
        merged = raw

    if overrides:
        merged = _apply_dot_overrides(merged, overrides)

    if _resolve:
        ctx = {
            "run_name": merged.get("run_name", "unnamed"),
            "artifacts_root": merged.get("paths", {}).get("artifacts_root", "artifacts"),
        }
        resolved = _resolve_placeholders(merged, ctx)
    else:
        resolved = merged
    resolved["_config_path"] = str(cfg_path)

    if validate:
        validate_config(resolved)
    return resolved


def validate_config(cfg: dict[str, Any]) -> None:
    """Enforce hard scientific & engineering invariants across all revision configs."""
    aug = cfg.get("augmentation", {})
    if float(aug.get("vertical_flip_p", 0.0)) > 0.0:
        raise ValueError("vertical_flip_p must be 0.0 (anatomically implausible per R7)")
    if float(aug.get("rotate90_p", 0.0)) > 0.0:
        raise ValueError("rotate90_p must be 0.0 (anatomically implausible per R7)")

    model = cfg.get("model", {})
    exp_group = cfg.get("experiment_group", "benchmark")
    if exp_group != "nnunet":
        arch = model.get("architecture")
        if arch not in ALLOWED_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture '{arch}'; allowed={ALLOWED_ARCHITECTURES}")

        loss = cfg.get("loss", {})
        loss_name = loss.get("name")
        if loss_name not in ALLOWED_LOSSES:
            raise ValueError(f"Unsupported loss '{loss_name}'; allowed={ALLOWED_LOSSES}")
        anneal_mode = loss.get("kl_anneal_mode", "linear")
        if anneal_mode not in ALLOWED_ANNEAL_MODES:
            raise ValueError(
                f"Unsupported kl_anneal_mode '{anneal_mode}'; allowed={ALLOWED_ANNEAL_MODES}"
            )
        if arch == "edl_unet" and loss_name == "dice_ce":
            raise ValueError("edl_unet cannot use dice_ce loss")
        if arch in ("softmax_unet", "mc_dropout_unet") and loss_name != "dice_ce":
            raise ValueError(f"{arch} must use dice_ce loss, got '{loss_name}'")

    ev = cfg.get("evaluation", {})
    if int(model.get("num_classes", 2)) == 2 and int(ev.get("calibration_bins", 10)) != 10:
        raise ValueError("For K=2 calibration on [0.5, 1.0], evaluation.calibration_bins must be 10 (R12)")


def _safe_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "not_installed"


def write_manifest(
    cfg: dict[str, Any],
    save_dir: Path | str,
    extra: dict[str, Any] | None = None,
    filename: str = "manifest.json",
) -> Path:
    """Persist resolved configuration and full runtime environment provenance."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    payload: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit_sha": _safe_git_sha(),
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "none",
            "gpu_name": gpu_name,
            "smp": _pkg_version("segmentation_models_pytorch"),
            "timm": _pkg_version("timm"),
            "albumentations": _pkg_version("albumentations"),
            "numpy": _pkg_version("numpy"),
        },
        "config": cfg,
    }
    if extra:
        payload["extra"] = extra
    return atomic_write_json(payload, out_dir / filename)
