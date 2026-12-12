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


def _collect_logit_diff_histograms(
    oof_archive_path: Path,
    roi_dilation_px: int,
    chunk_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass accumulation of float16 logit-difference counts (2 MB RAM).

    PredictionArchive stores logits in float16, so binning `d = z_1 - z_0` onto the
    65,536 IEEE-754 float16 bit patterns preserves archive precision while eliminating
    ~50 redundant `.npz` decompressions during `minimize_scalar`.
    """
    kernel = make_disk_kernel(roi_dilation_px)
    g_pos = np.zeros(65536, dtype=np.int64)
    g_neg = np.zeros(65536, dtype=np.int64)
    r_pos = np.zeros(65536, dtype=np.int64)
    r_neg = np.zeros(65536, dtype=np.int64)

    for chunk in PredictionArchive.iter_chunks(
        oof_archive_path, chunk_size=chunk_size, load_logits=True, load_strength=False
    ):
        assert chunk.member_logits is not None
        mean_logits = chunk.member_logits.mean(axis=0)  # (B, 2, H, W) float32
        diff = np.nan_to_num(
            mean_logits[:, 1] - mean_logits[:, 0], nan=0.0, posinf=65000.0, neginf=-65000.0
        )
        idx = np.clip(diff, -65000.0, 65000.0).astype(np.float16).view(np.uint16)
        y_pos = chunk.targets > 0

        g_pos += np.bincount(idx[y_pos].ravel(), minlength=65536)
        g_neg += np.bincount(idx[~y_pos].ravel(), minlength=65536)

        for i in range(len(chunk.targets)):
            roi = cv2.dilate(chunk.targets[i], kernel, iterations=1) > 0
            if roi.any():
                idx_r = idx[i][roi]
                yp_r = y_pos[i][roi]
                r_pos += np.bincount(idx_r[yp_r], minlength=65536)
                r_neg += np.bincount(idx_r[~yp_r], minlength=65536)

    active = (g_pos + g_neg) > 0
    d_vals = np.flatnonzero(active).astype(np.uint16).view(np.float16).astype(np.float64)
    return d_vals, g_pos[active], g_neg[active], r_pos[active], r_neg[active]


def _hist_nll(
    d_vals: np.ndarray,
    pos_cnt: np.ndarray,
    neg_cnt: np.ndarray,
    temperature: float,
    eps: float = 1e-7,
) -> float:
    total = int(pos_cnt.sum() + neg_cnt.sum())
    if total == 0:
        return 0.0
    t = max(float(temperature), 1e-4)
    scaled = np.clip(d_vals / t, -40.0, 40.0)
    p_fg = np.clip(1.0 / (1.0 + np.exp(-scaled)), eps, 1.0 - eps)
    nll_sum = float(np.sum(pos_cnt * (-np.log(p_fg)) + neg_cnt * (-np.log(1.0 - p_fg))))
    return nll_sum / float(total)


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

    d_vals, g_pos, g_neg, r_pos, r_neg = _collect_logit_diff_histograms(
        path, roi_dilation_px=roi_dilation_px
    )
    raw_g = _hist_nll(d_vals, g_pos, g_neg, 1.0)
    raw_roi = _hist_nll(d_vals, r_pos, r_neg, 1.0)

    res_g = minimize_scalar(
        lambda t: _hist_nll(d_vals, g_pos, g_neg, t),
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 40},
    )
    res_roi = minimize_scalar(
        lambda t: _hist_nll(d_vals, r_pos, r_neg, t),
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
