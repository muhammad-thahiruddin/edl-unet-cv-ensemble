"""Post-hoc Temperature Scaling fitted STRICTLY on out-of-fold validation logits (R9, R12, R19)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from brain_uq.inference.signals import make_disk_kernel
from brain_uq.utils.io import PredictionArchive


def apply_temperature_to_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature T > 0 to 2-class logits (..., 2, H, W) -> foreground prob (..., H, W)."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float32) / t
    # Numerically stable 2-class softmax foreground probability: sigmoid(z_1 - z_0)
    diff = np.clip(scaled[..., 1, :, :] - scaled[..., 0, :, :], -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-diff))).astype(np.float32)


def _streaming_nll(
    oof_archive_path: Path,
    temperature: float,
    roi_only: bool,
    roi_dilation_px: int,
    chunk_size: int = 32,
    eps: float = 1e-7,
) -> float:
    kernel = make_disk_kernel(roi_dilation_px) if roi_only else None
    nll_sum = 0.0
    pix_count = 0

    for chunk in PredictionArchive.iter_chunks(
        oof_archive_path, chunk_size=chunk_size, load_logits=True, load_strength=False
    ):
        assert chunk.member_logits is not None
        # Average logits across M members (M=1 for OOF) -> (B, 2, H, W)
        mean_logits = chunk.member_logits.mean(axis=0)
        p_fg = np.clip(apply_temperature_to_logits(mean_logits, temperature), eps, 1.0 - eps)
        y = chunk.targets.astype(np.float32)
        nll_map = -(y * np.log(p_fg) + (1.0 - y) * np.log(1.0 - p_fg))

        if roi_only and kernel is not None:
            for i in range(len(y)):
                roi = cv2.dilate(chunk.targets[i], kernel, iterations=1) > 0
                if roi.any():
                    nll_sum += float(nll_map[i][roi].sum())
                    pix_count += int(roi.sum())
        else:
            nll_sum += float(nll_map.sum())
            pix_count += int(nll_map.size)

    return nll_sum / max(pix_count, 1)


def fit_temperature_oof(
    oof_archive_path: Path | str,
    roi_dilation_px: int = 10,
    bounds: tuple[float, float] = (0.05, 10.0),
) -> dict[str, Any]:
    """Fit `T_global` (global NLL) and `T_tumor` (fixed dilated-GT ROI NLL) strictly on OOF logits.

    Raises ValueError if given a non-OOF archive (hard test-leakage guard, R19).
    """
    path = Path(oof_archive_path)
    meta = PredictionArchive.load_meta(path)
    if meta.get("split") != "oof":
        raise ValueError(
            f"fit_temperature_oof REQUIRES split=='oof', got split={meta.get('split')!r} (R19 guard)"
        )
    if not meta.get("has_logits", False):
        raise ValueError(f"Archive {path} does not contain member_logits required for Temperature Scaling")

    raw_g = _streaming_nll(path, 1.0, roi_only=False, roi_dilation_px=roi_dilation_px)
    raw_roi = _streaming_nll(path, 1.0, roi_only=True, roi_dilation_px=roi_dilation_px)

    res_g = minimize_scalar(
        lambda t: _streaming_nll(path, t, roi_only=False, roi_dilation_px=roi_dilation_px),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 40},
    )
    res_roi = minimize_scalar(
        lambda t: _streaming_nll(path, t, roi_only=True, roi_dilation_px=roi_dilation_px),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 40},
    )

    return {
        "variant": meta.get("variant", "unknown"),
        "T_global": float(res_g.x),
        "T_tumor": float(res_roi.x),
        "oof_nll_raw_g": float(raw_g),
        "oof_nll_ts_g": float(res_g.fun),
        "oof_nll_raw_roi": float(raw_roi),
        "oof_nll_ts_roi": float(res_roi.fun),
    }


def export_temperature_scaled_archive(
    src_archive_path: Path | str,
    temperature: float,
    out_npz: Path | str,
    tag: str = "ts_global",
    chunk_size: int = 32,
) -> Path:
    """Create a temperature-scaled PredictionArchive from an existing Softmax archive with logits."""
    src = Path(src_archive_path)
    meta = PredictionArchive.load_meta(src)
    if not meta.get("has_logits", False):
        raise ValueError(f"Source archive {src} lacks member_logits")

    n = int(meta["N"])
    m = int(meta["M"])
    h = int(meta["H"])
    w = int(meta["W"])
    uids: list[str] = []
    targets = np.empty((n, h, w), dtype=np.uint8)
    scaled_probs = np.empty((m, n, h, w), dtype=np.float16)

    for chunk in PredictionArchive.iter_chunks(src, chunk_size=chunk_size, load_logits=True, load_strength=False):
        assert chunk.member_logits is not None
        uids.extend(chunk.sample_uids.tolist())
        targets[chunk.start : chunk.end] = chunk.targets
        scaled_probs[:, chunk.start : chunk.end] = apply_temperature_to_logits(
            chunk.member_logits, temperature
        ).astype(np.float16)

    new_meta = {
        **meta,
        "variant": f"{meta.get('variant', 'softmax')}_{tag}",
        "temperature": float(temperature),
        "ts_mode": tag,
    }
    return PredictionArchive.save(
        path=out_npz,
        sample_uids=uids,
        targets=targets,
        member_probs=scaled_probs,
        meta=new_meta,
    )
