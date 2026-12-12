"""Fig. 3: Curated 6-row qualitative prediction & uncertainty grid (3 typical incl. pituitary
+ 3 failure cases Dice < 0.50) with uniform color scales across rows and zero title overlap (R2, R10).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brain_uq.data.preprocessing import preprocess_image_and_mask
from brain_uq.viz.style import apply_ijist_style


def select_curated_six_rows(per_image_df: pd.DataFrame) -> pd.DataFrame:
    """Select 3 median/typical slices (1 gl, 1 me, 1 pi) + 3 difficult/failure slices (Dice < 0.50)."""
    chosen_indices: list[int] = []
    # 3 typical (closest to class median Dice)
    for tt in ("gl", "me", "pi"):
        sub = per_image_df[per_image_df["tumor_type"] == tt]
        if len(sub) > 0:
            med = float(sub["dice"].median())
            idx = int((sub["dice"] - med).abs().idxmin())
            chosen_indices.append(idx)

    # 3 failures (prefer Dice < 0.50 spanning tumor types; fallback to lowest Dice slices)
    rem = per_image_df.drop(index=chosen_indices, errors="ignore")
    fails = rem[rem["dice"] < 0.50].sort_values("dice")
    pool = fails if len(fails) >= 3 else rem.sort_values("dice")
    used_tt: set[str] = set()
    for idx, row in pool.iterrows():
        if len(chosen_indices) >= 6:
            break
        tt = str(row["tumor_type"])
        if tt not in used_tt or len(pool) <= 3:
            chosen_indices.append(int(idx))
            used_tt.add(tt)
    for idx in pool.index:
        if len(chosen_indices) >= 6:
            break
        if int(idx) not in chosen_indices:
            chosen_indices.append(int(idx))

    return per_image_df.loc[chosen_indices].copy().reset_index(drop=True)


def plot_predictions_grid(
    rows_meta: pd.DataFrame,
    samples_data: list[dict[str, Any]],
    data_root: Path | str,
    out_prefix: Path | str,
    img_size: int = 256,
) -> list[Path]:
    """Render curated qualitative grid with UNIFORM color scales per uncertainty column (R2, R10).

    Each item in `samples_data` corresponds to a row in `rows_meta` and provides:
      `pred`, `gt`, `U_EDL` (optional), `U_Ens`, `H_total`, `dice`.
    """
    apply_ijist_style()
    root = Path(data_root).resolve()
    n_rows = len(samples_data)
    has_edl = all("U_EDL" in s and s["U_EDL"] is not None for s in samples_data)
    sig_cols = (["U_EDL", "U_Ens", "H_total"] if has_edl else ["U_Ens", "H_total"])
    col_titles = (
        ["Input MRI", "Ground Truth", "Prediction", r"Vacuity ($U_{\mathrm{EDL}}$)", r"Variance ($U_{\mathrm{Ens}}$)", r"Entropy ($H$)"]
        if has_edl
        else ["Input MRI", "Ground Truth", "Prediction", r"Variance ($U_{\mathrm{Ens}}$)", r"Entropy ($H$)"]
    )
    n_cols = len(col_titles)

    # Fixed uniform vmax per uncertainty column across ALL rows (99.5th percentile, R2)
    col_vmax: dict[str, float] = {}
    for sk in sig_cols:
        all_vals = np.concatenate([np.asarray(s[sk]).ravel() for s in samples_data])
        vmax = float(np.percentile(all_vals, 99.5))
        col_vmax[sk] = max(vmax, 1e-4)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.2, 7.6), dpi=300)
    if n_rows == 1:
        axes = axes[None, :]

    tt_names = {"gl": "Glioma", "me": "Meningioma", "pi": "Pituitary"}
    pl_names = {"ax": "Ax", "co": "Co", "sa": "Sa"}
    ims_for_cbar: dict[str, Any] = {}
    for r_i in range(n_rows):
        row = rows_meta.iloc[r_i]
        sd = samples_data[r_i]
        raw = cv2.imread(str(root / str(row["img_rel_path"])), cv2.IMREAD_GRAYSCALE)
        img256, _ = preprocess_image_and_mask(raw, None, size=img_size)
        gt = (np.asarray(sd["gt"]) > 0).astype(np.uint8)
        pred = (np.asarray(sd["pred"]) > 0).astype(np.uint8)

        axes[r_i, 0].imshow(img256, cmap="gray")
        axes[r_i, 1].imshow(img256, cmap="gray")
        axes[r_i, 1].contour(gt, levels=[0.5], colors="#00E676", linewidths=1.0)
        axes[r_i, 2].imshow(img256, cmap="gray")
        axes[r_i, 2].contour(gt, levels=[0.5], colors="#00E676", linewidths=0.85, linestyles="--")
        if pred.sum() > 0:
            axes[r_i, 2].contour(pred, levels=[0.5], colors="#FF5252", linewidths=1.0)

        tt_lbl = tt_names.get(str(row["tumor_type"]), str(row["tumor_type"]).upper())
        pl_lbl = pl_names.get(str(row["plane"]), str(row["plane"]).upper())
        grp = "Typical" if r_i < 3 else "Failure"
        axes[r_i, 0].set_ylabel(f"{grp}\n{tt_lbl} ({pl_lbl})", fontsize=7.5, labelpad=4)

        # Dice badge placed inside lower-left corner (NEVER overlapping headers, R10)
        tag = f"Dice={sd['dice']:.3f}"
        axes[r_i, 2].text(
            5,
            img_size - 10,
            tag,
            color="white",
            fontsize=7.0,
            bbox={"facecolor": "black", "alpha": 0.72, "pad": 1.6, "edgecolor": "none"},
        )

        for c_off, sk in enumerate(sig_cols):
            ax = axes[r_i, 3 + c_off]
            im = ax.imshow(sd[sk], cmap="inferno", vmin=0.0, vmax=col_vmax[sk])
            ims_for_cbar[sk] = im

        for c_i in range(n_cols):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes[r_i, c_i].set_title(col_titles[c_i], fontsize=8.5, pad=6)

    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.09, right=0.99, bottom=0.09, top=0.94)
    for c_off, sk in enumerate(sig_cols):
        pos = axes[-1, 3 + c_off].get_position()
        pad_x = 0.07 * pos.width
        cax = fig.add_axes([pos.x0 + pad_x, 0.045, pos.width - 2 * pad_x, 0.014])
        cb = fig.colorbar(ims_for_cbar[sk], cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=6.6)
        cb.set_ticks([0.0, round(col_vmax[sk] / 2.0, 4 if col_vmax[sk] < 0.02 else 2), round(col_vmax[sk], 4 if col_vmax[sk] < 0.02 else 2)])
        if col_vmax[sk] < 0.02:
            cb.ax.set_xticklabels([f"{t:.4f}" if t > 0 else "0" for t in cb.get_ticks()])
        else:
            cb.ax.set_xticklabels([f"{t:.2f}" if t > 0 else "0" for t in cb.get_ticks()])

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved
