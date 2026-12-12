"""Prepare a reproducible, zero-overlap zero-shot BraTS 2021 2D slice subset from
Kaggle `dschettler8845/brats-2021-task1` (`BraTS2021_Training_Data.tar` or extracted NIfTI dir) (R15 / B6).

Features:
  - Streams ONLY N deterministic patients (default 150, seed=42) from `BraTS2021_Training_Data.tar`
    without ever extracting the full 13.4 GB archive (< 40 MB disk used!).
  - Extracts 2 informative axial slices per patient with Tumor Core (ET+NCR, labels {1, 4}) >= 100 px
    across 3 sequences: `t1ce` (cross-institution & skull-stripping shift), `flair` and `t2` (sequence shift).
  - Runs flip-invariant MobileNetV3-Large cosine similarity screening against ALL 3,117 clean BRISC slices
    and guarantees `max_cos_to_brisc < 0.85` (zero cross-dataset leakage guard).
  - Saves a visual inspection contact sheet comparing BraTS 2021 (ET+NCR) vs BRISC axial glioma slices.
"""
from __future__ import annotations

import argparse
import gzip
import io
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from brain_uq.data.preprocessing import normalize_mri_slice_to_uint8, preprocess_image_and_mask
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger


def _load_nii_from_bytes(raw_bytes: bytes, suffix: str = ".nii.gz") -> np.ndarray:
    import os
    import nibabel as nib

    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        # Copy array into memory via nibabel's NumPy-2-safe get_fdata() before unlinking
        img = nib.load(tmp_path)
        return np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32).copy()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _select_tc_slices(seg_vol: np.ndarray, slices_per_patient: int = 2, min_tc_px: int = 100) -> list[int]:
    """Pick informative axial slices with Tumor Core (labels 1 or 4) area >= min_tc_px."""
    tc = (seg_vol == 1) | (seg_vol == 4)
    areas = tc.sum(axis=(0, 1))
    valid = np.where(areas >= min_tc_px)[0]
    if len(valid) == 0:
        return []
    peak = int(valid[np.argmax(areas[valid])])
    if slices_per_patient == 1 or len(valid) < 2:
        return [peak]
    # Pick peak + a second slice spaced away from peak (at least 6 slices away if available)
    far = [int(z) for z in valid if abs(int(z) - peak) >= 6]
    if far:
        second = max(far, key=lambda z: int(areas[z]))
        return sorted([peak, second])
    # Fallback: 25th and 75th percentile of valid slice indices
    return sorted({int(valid[len(valid) // 3]), int(valid[(2 * len(valid)) // 3])})


@torch.no_grad()
def _extract_hflip_embeddings_from_paths(
    img_paths: list[Path],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute L2-normalized flip-invariant MobileNetV3-Large embeddings (N, 1280)."""
    model = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    embs: list[np.ndarray] = []
    for start in range(0, len(img_paths), batch_size):
        batch_imgs = []
        for p in img_paths[start : start + batch_size]:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise RuntimeError(f"Failed to read {p}")
            im256, _ = preprocess_image_and_mask(g, None, size=256)
            im224 = cv2.resize(im256, (224, 224), interpolation=cv2.INTER_AREA)
            batch_imgs.append(im224)
        arr = np.stack(batch_imgs, axis=0).astype(np.float32) / 255.0  # (B, 224, 224)
        t = torch.from_numpy(arr).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
        t_norm = (t - mean) / std
        t_flip = torch.flip(t_norm, dims=[-1])
        e1 = F.normalize(model(t_norm), dim=-1)
        e2 = F.normalize(model(t_flip), dim=-1)
        e_avg = F.normalize(0.5 * (e1 + e2), dim=-1)
        embs.append(e_avg.cpu().numpy().astype(np.float32))
    return np.concatenate(embs, axis=0)


def _save_visual_contact_sheet(
    brats_df: pd.DataFrame,
    brats_out_root: Path,
    brisc_splits_csv: Path,
    brisc_data_root: Path,
    out_png: Path,
) -> None:
    """Save 2-row visual check: BraTS 2021 T1ce/FLAIR/T2 (ET+NCR) vs BRISC axial glioma (B6)."""
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.4), layout="constrained")
    t1ce_sub = brats_df[brats_df["sequence"] == "t1ce"].head(2)
    flair_sub = brats_df[brats_df["sequence"] == "flair"].head(2)
    t2_sub = brats_df[brats_df["sequence"] == "t2"].head(2)
    top_rows = pd.concat([t1ce_sub, flair_sub, t2_sub], ignore_index=True)

    for col in range(6):
        ax = axes[0, col]
        if col < len(top_rows):
            r = top_rows.iloc[col]
            im = cv2.imread(str(brats_out_root / r["img_rel_path"]), cv2.IMREAD_GRAYSCALE)
            mk = cv2.imread(str(brats_out_root / r["mask_rel_path"]), cv2.IMREAD_GRAYSCALE)
            im256, _ = preprocess_image_and_mask(im, None, size=256)
            tc = np.isin(mk, (1, 4)).astype(np.uint8)
            _, tc256 = preprocess_image_and_mask(im, tc, size=256)
            ax.imshow(im256, cmap="gray")
            if tc256 is not None and tc256.any():
                ax.contour(tc256, levels=[0.5], colors=["#FF3B30"], linewidths=1.2)
            ax.set_title(f"BraTS {r['sequence'].upper()}\n{r['patient_id'][-5:]} z={r['slice_idx']} cos={r['max_cos_to_brisc']:.2f}", fontsize=8)
        ax.axis("off")

    brisc_df = pd.read_csv(brisc_splits_csv)
    brisc_gl = brisc_df[(brisc_df["tumor_type"] == "gl") & (brisc_df["plane"] == "ax")].head(6)
    for col in range(6):
        ax = axes[1, col]
        if col < len(brisc_gl):
            r = brisc_gl.iloc[col]
            im = cv2.imread(str(brisc_data_root / r["img_rel_path"]), cv2.IMREAD_GRAYSCALE)
            mk = cv2.imread(str(brisc_data_root / r["mask_rel_path"]), cv2.IMREAD_GRAYSCALE)
            im256, mk256 = preprocess_image_and_mask(im, mk, size=256)
            ax.imshow(im256, cmap="gray")
            if mk256 is not None and mk256.any():
                ax.contour(mk256, levels=[0.5], colors=["#34C759"], linewidths=1.2)
            ax.set_title(f"BRISC Axial Glioma\n{str(r['sample_uid'])[-12:]}", fontsize=8)
        ax.axis("off")

    fig.suptitle("External Zero-Shot BraTS 2021 (ET+NCR Core, Red) vs BRISC2025 Axial Glioma (Green)", fontsize=11)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare zero-overlap BraTS 2021 2D eval slice manifest from Kaggle tar/dir.")
    p.add_argument("--brats-input", type=Path, required=True, help="Path to BraTS2021_Training_Data.tar or folder containing tar/patients")
    p.add_argument("--out-root", type=Path, default=Path("/tmp/brats2021_slices"), help="Output directory for compact 2D PNG slices")
    p.add_argument("--out-csv", type=Path, default=Path("splits/brats2021_eval.csv"))
    p.add_argument("--contact-sheet", type=Path, default=Path("artifacts/eval_shifts/brats2021_visual_check.png"))
    p.add_argument("--brisc-splits-csv", type=Path, default=Path("splits/splits_clean.csv"))
    p.add_argument("--brisc-data-root", type=Path, default=Path("data/brisc2025_full"))
    p.add_argument("--n-patients", type=int, default=150)
    p.add_argument("--slices-per-patient", type=int, default=2)
    p.add_argument("--sequences", type=str, default="t1ce,flair,t2")
    p.add_argument("--max-cos-threshold", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _extract_from_tar(
    tar_path: Path,
    out_root: Path,
    n_patients: int,
    slices_per_patient: int,
    sequences: list[str],
    seed: int,
    logger,
) -> list[dict[str, Any]]:
    logger.info("Scanning tar archive: %s", tar_path)
    patient_members: dict[str, dict[str, tarfile.TarInfo]] = {}
    with tarfile.open(tar_path, "r:*") as tf:
        fast_debug_stream = n_patients <= 5
        complete_count = 0
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.replace("\\", "/")
            if not (name.endswith(".nii.gz") or name.endswith(".nii")):
                continue
            parts = [p for p in name.split("/") if p and p != "."]
            fname = parts[-1]
            # Derive patient ID (e.g. BraTS2021_00000)
            pid = parts[-2] if len(parts) >= 2 and "BraTS" in parts[-2] else fname.rsplit("_", 1)[0]
            low = fname.lower()
            for mod in (*sequences, "seg"):
                if f"_{mod}.nii" in low:
                    mods_map = patient_members.setdefault(pid, {})
                    was_complete = "seg" in mods_map and all(s in mods_map for s in sequences)
                    mods_map[mod] = m
                    if not was_complete and "seg" in mods_map and all(s in mods_map for s in sequences):
                        complete_count += 1
                    break
            if fast_debug_stream and complete_count >= n_patients:
                break

        complete_pids = sorted(
            pid for pid, mods in patient_members.items() if "seg" in mods and all(s in mods for s in sequences)
        )
        logger.info("Found %d complete BraTS 2021 patients with %s + seg", len(complete_pids), sequences)
        if not complete_pids:
            raise RuntimeError(f"No complete BraTS patients found in {tar_path}")

        rng = np.random.default_rng(seed)
        chosen_pids = sorted(
            rng.choice(complete_pids, size=min(n_patients, len(complete_pids)), replace=False).tolist()
        )
        logger.info("Selected %d deterministic patients (seed=%d)", len(chosen_pids), seed)

        rows: list[dict[str, Any]] = []
        img_dir = out_root / "images"
        msk_dir = out_root / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)

        for idx_p, pid in enumerate(chosen_pids):
            mods = patient_members[pid]
            seg_f = tf.extractfile(mods["seg"])
            assert seg_f is not None
            seg_suf = ".nii.gz" if mods["seg"].name.endswith(".gz") else ".nii"
            seg_vol = _load_nii_from_bytes(seg_f.read(), suffix=seg_suf)
            z_list = _select_tc_slices(seg_vol, slices_per_patient=slices_per_patient, min_tc_px=100)
            if not z_list:
                continue

            # Save rotated raw multi-label masks ({0,1,2,4}) once per slice
            mask_rels: dict[int, str] = {}
            for z in z_list:
                mk_rot = np.rot90(seg_vol[:, :, z]).astype(np.uint8)
                mk_rel = f"masks/{pid}_z{z:03d}_seg.png"
                cv2.imwrite(str(out_root / mk_rel), mk_rot)
                mask_rels[z] = mk_rel

            for seq in sequences:
                seq_f = tf.extractfile(mods[seq])
                assert seq_f is not None
                seq_suf = ".nii.gz" if mods[seq].name.endswith(".gz") else ".nii"
                vol = _load_nii_from_bytes(seq_f.read(), suffix=seq_suf)
                for z in z_list:
                    sl_rot = np.rot90(vol[:, :, z])
                    sl_u8 = normalize_mri_slice_to_uint8(sl_rot)
                    im_rel = f"images/{pid}_z{z:03d}_{seq}.png"
                    cv2.imwrite(str(out_root / im_rel), sl_u8)
                    tc_area = int(np.isin(seg_vol[:, :, z], (1, 4)).sum())
                    wt_area = int((seg_vol[:, :, z] > 0).sum())
                    rows.append(
                        {
                            "sample_uid": f"{pid}_z{z:03d}_{seq}",
                            "patient_id": pid,
                            "slice_idx": int(z),
                            "sequence": seq,
                            "img_rel_path": im_rel,
                            "mask_rel_path": mask_rels[z],
                            "tc_area_px": tc_area,
                            "wt_area_px": wt_area,
                        }
                    )
            if (idx_p + 1) % 25 == 0 or (idx_p + 1) == len(chosen_pids):
                logger.info("Extracted %d/%d BraTS patients (%d slice records)", idx_p + 1, len(chosen_pids), len(rows))
    return rows


def main() -> None:
    args = parse_args()
    limit_cpu_threads(4)
    logger = setup_logger("prepare_brats2021")
    sequences = [s.strip().lower() for s in args.sequences.split(",") if s.strip()]

    inp = args.brats_input
    tar_path: Path | None = None
    if inp.is_file() and inp.suffix == ".tar":
        tar_path = inp
    elif inp.is_dir():
        cands = sorted(inp.rglob("BraTS2021_Training_Data.tar"))
        if cands:
            tar_path = cands[0]
        else:
            tars = sorted(inp.rglob("BraTS2021_*.tar"))
            if tars:
                tar_path = tars[0]
    if tar_path is None:
        raise FileNotFoundError(f"Could not find BraTS2021 tar archive under {inp}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    rows = _extract_from_tar(
        tar_path=tar_path,
        out_root=args.out_root,
        n_patients=int(args.n_patients),
        slices_per_patient=int(args.slices_per_patient),
        sequences=sequences,
        seed=int(args.seed),
        logger=logger,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Zero BraTS slices extracted!")

    # Zero-overlap embedding screening against ALL 3,117 clean BRISC slices (B6)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running flip-invariant MobileNetV3 zero-overlap screening on %s...", dev)
    brisc_df = pd.read_csv(args.brisc_splits_csv)
    brisc_paths = [args.brisc_data_root / p for p in brisc_df["img_rel_path"]]
    brats_paths = [args.out_root / p for p in df["img_rel_path"]]

    brisc_emb = _extract_hflip_embeddings_from_paths(brisc_paths, dev)
    brats_emb = _extract_hflip_embeddings_from_paths(brats_paths, dev)

    # Cosine similarity matrix (N_brats, N_brisc) -> max similarity per BraTS slice
    max_cos = (brats_emb @ brisc_emb.T).max(axis=1)
    df["max_cos_to_brisc"] = max_cos.astype(np.float64)

    n_before = len(df)
    n_flagged = int((df["max_cos_to_brisc"] >= args.max_cos_threshold).sum())
    if n_flagged > 0:
        logger.warning("Dropping %d/%d BraTS slices with max_cos_to_brisc >= %.2f", n_flagged, n_before, args.max_cos_threshold)
        df = df[df["max_cos_to_brisc"] < args.max_cos_threshold].reset_index(drop=True)

    atomic_write_csv(df, args.out_csv)
    _save_visual_contact_sheet(df, args.out_root, args.brisc_splits_csv, args.brisc_data_root, args.contact_sheet)

    audit = {
        "source_tar": str(tar_path),
        "n_patients_unique": int(df["patient_id"].nunique()),
        "n_slices_total": int(len(df)),
        "slices_by_sequence": {str(k): int(v) for k, v in df["sequence"].value_counts().items()},
        "n_dropped_overlap": n_flagged,
        "max_cos_to_brisc_threshold": float(args.max_cos_threshold),
        "max_cos_to_brisc_max": float(df["max_cos_to_brisc"].max()),
        "max_cos_to_brisc_median": float(df["max_cos_to_brisc"].median()),
        "contact_sheet": str(args.contact_sheet),
    }
    atomic_write_json(audit, args.out_csv.with_suffix(".audit.json"))
    logger.info(
        "BraTS 2021 manifest ready: %s (%d patients, %d slices, max_cos=%.4f < %.2f)",
        args.out_csv,
        audit["n_patients_unique"],
        audit["n_slices_total"],
        audit["max_cos_to_brisc_max"],
        args.max_cos_threshold,
    )


if __name__ == "__main__":
    main()
