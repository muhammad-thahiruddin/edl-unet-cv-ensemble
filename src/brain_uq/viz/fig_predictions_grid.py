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
        ["Input MRI", "Ground Truth", "Prediction", "U_EDL (Vacuity)", "U_Ens (Variance)", "Entropy (H)"]
        if has_edl
        else ["Input MRI", "Ground Truth", "Prediction", "U_Ens (Variance)", "Entropy (H)"]
    )
    n_cols = len(col_titles)

    # Fixed uniform vmax per uncertainty column across ALL rows (99th percentile, R2)
    col_vmax: dict[str, float] = {}
    for sk in sig_cols:
        all_vals = np.concatenate([np.asarray(s[sk]).ravel() for s in samples_data])
        vmax = float(np.percentile(all_vals, 99.5))
        col_vmax[sk] = max(vmax, 1e-4)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.55 * n_cols, 1.55 * n_rows + 0.6), dpi=300)
    if n_rows == 1:
        axes = axes[None, :]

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
        axes[r_i, 2].contour(gt, levels=[0.5], colors="#00E676", linewidths=0.8, linestyles="--")
        axes[r_i, 2].contour(pred, levels=[0.5], colors="#FF5252", linewidths=1.0)

        # Row annotation placed inside lower-left badge (NEVER overlapping column headers, R10)
        tag = f"{str(row['tumor_type']).upper()}/{str(row['plane']).upper()} | Dice={sd['dice']:.3f}"
        axes[r_i, 2].text(
            4,
            img_size - 8,
            tag,
            color="white",
            fontsize=6.5,
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.5, "edgecolor": "none"},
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

    fig.subplots_adjust(wspace=0.06, hspace=0.08, bottom=0.10, top=0.92)
    for c_off, sk in enumerate(sig_cols):
        pos = axes[-1, 3 + c_off].get_position()
        cax = fig.add_axes([pos.x0, 0.04, pos.width, 0.018])
        cb = fig.colorbar(ims_for_cbar[sk], cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7.0)

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved
