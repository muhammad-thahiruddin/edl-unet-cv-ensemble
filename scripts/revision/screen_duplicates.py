"""Two-layer exact/near-duplicate and patient-proxy screening on BRISC (Isu 1 / R6).

Non-destructive CPU diagnostic designed for a 4 GB RAM laptop.
Analyses all 4,793 segmentation slices (3,933 train + 860 test) using:
  Layer 1 (exact & perceptual):
    - SHA-256 of raw file bytes
    - MD5 of decoded grayscale pixel array
    - 64-bit pHash and dHash (including horizontal-flip check)
  Layer 2 (structural & semantic similarity for adjacent same-patient slices):
    - 32x32 zero-mean unit-norm grayscale spatial cosine (NCC)
    - Frozen ImageNet-pretrained deep embeddings (default: mobilenetv3_large_100.ra_in1k)

Outputs (under outputs_new/revision/duplicate_screening/):
  - features_cache.npz + metadata.csv   (cached features for fast re-analysis)
  - screening_report.md + .json         (quantitative tables: within-train, within-test,
                                         cross train-test, consecutive-ID test, clustering)
  - contact_sheets/*.png                (visual calibration grids at multiple thresholds)

Usage:
    python scripts/revision/screen_duplicates.py
    python scripts/revision/screen_duplicates.py --backbone mobilenetv3_large_100.ra_in1k
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cv_ensemble.data.parsing import parse_filename

DATA_TRAIN = ROOT / "data" / "train" / "images"
DATA_TEST = ROOT / "data" / "test" / "images"
OUT_DIR = ROOT / "outputs_new" / "revision" / "duplicate_screening"
SHEETS_DIR = OUT_DIR / "contact_sheets"

# 8-bit popcount LUT for fast vectorized Hamming distance on uint64 hashes
_POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def hash_to_u64(h: imagehash.ImageHash) -> np.uint64:
    bits = h.hash.ravel().astype(np.uint8)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return val


def hamming_matrix_u64(a: np.ndarray, b: np.ndarray | None = None, chunk: int = 256) -> np.ndarray:
    """Pairwise Hamming distance (uint8) between uint64 hash arrays."""
    if b is None:
        b = a
    n, m = len(a), len(b)
    out = np.empty((n, m), dtype=np.uint8)
    b_bytes = b.view(np.uint8).reshape(m, 8)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        a_bytes = a[i:j].view(np.uint8).reshape(j - i, 1, 8)
        xor = np.bitwise_xor(a_bytes, b_bytes[None, :, :])
        out[i:j] = _POPCNT8[xor].sum(axis=2, dtype=np.uint8)
    return out


def collect_metadata() -> pd.DataFrame:
    rows = []
    for split, d in (("train", DATA_TRAIN), ("test", DATA_TEST)):
        for p in sorted(d.glob("*.jpg")):
            meta = parse_filename(p.name)
            rows.append({
                "split": split,
                "filename": p.name,
                "img_path": str(p),
                "sample_id": meta["sample_id"],
                "sample_num": int(meta["sample_id"]) if meta["sample_id"].isdigit() else -1,
                "tumor_type": meta["tumor_type"],
                "plane": meta["plane"],
                "stratum": f"{meta['tumor_type']}_{meta['plane']}",
            })
    return pd.DataFrame(rows)


def extract_features(df: pd.DataFrame, backbone: str, batch_size: int, force: bool) -> dict:
    cache_npz = OUT_DIR / f"features_{backbone.replace('.', '_')}.npz"
    cache_csv = OUT_DIR / "metadata.csv"
    if cache_npz.exists() and cache_csv.exists() and not force:
        log(f"Loading cached features from {cache_npz.name}")
        meta_df = pd.read_csv(cache_csv)
        z = np.load(cache_npz, allow_pickle=False)
        return {
            "meta": meta_df,
            "phash": z["phash"],
            "phash_hflip": z["phash_hflip"],
            "dhash": z["dhash"],
            "dhash_hflip": z["dhash_hflip"],
            "ncc_vec": z["ncc_vec"],
            "emb": z["emb"],
        }

    n = len(df)
    log(f"Pass 1/2: SHA-256, pixel MD5, pHash/dHash (+hflip), 32x32 NCC for {n} images...")
    sha256_list, pixmd5_list, w_list, h_list = [], [], [], []
    phash = np.zeros(n, dtype=np.uint64)
    phash_hf = np.zeros(n, dtype=np.uint64)
    dhash = np.zeros(n, dtype=np.uint64)
    dhash_hf = np.zeros(n, dtype=np.uint64)
    ncc_vec = np.zeros((n, 32 * 32), dtype=np.float32)

    for i, path in enumerate(df["img_path"]):
        raw = Path(path).read_bytes()
        sha256_list.append(hashlib.sha256(raw).hexdigest())
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        h_px, w_px = gray.shape[:2]
        w_list.append(w_px)
        h_list.append(h_px)
        pixmd5_list.append(hashlib.md5(gray.tobytes()).hexdigest())

        pil = Image.fromarray(gray)
        pil_hf = pil.transpose(Image.FLIP_LEFT_RIGHT)
        phash[i] = hash_to_u64(imagehash.phash(pil))
        phash_hf[i] = hash_to_u64(imagehash.phash(pil_hf))
        dhash[i] = hash_to_u64(imagehash.dhash(pil))
        dhash_hf[i] = hash_to_u64(imagehash.dhash(pil_hf))

        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small -= small.mean()
        norm = float(np.linalg.norm(small))
        if norm > 1e-8:
            small /= norm
        ncc_vec[i] = small

        if (i + 1) % 1000 == 0 or i + 1 == n:
            log(f"  hashed {i + 1}/{n}")

    meta_df = df.copy()
    meta_df["width"] = w_list
    meta_df["height"] = h_list
    meta_df["sha256"] = sha256_list
    meta_df["pixel_md5"] = pixmd5_list

    log(f"Pass 2/2: extracting frozen pretrained embeddings ({backbone}) on CPU...")
    import timm
    import torch

    torch.set_num_threads(3)
    model = timm.create_model(backbone, pretrained=True, num_classes=0)
    model.eval()
    data_cfg = timm.data.resolve_model_data_config(model)
    in_size = data_cfg["input_size"][-1]
    mean = np.array(data_cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(data_cfg["std"], dtype=np.float32).reshape(1, 3, 1, 1)

    emb_chunks = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_np = np.empty((end - start, 3, in_size, in_size), dtype=np.float32)
            for j, idx in enumerate(range(start, end)):
                g = cv2.imread(meta_df["img_path"].iloc[idx], cv2.IMREAD_GRAYSCALE)
                g = cv2.resize(g, (in_size, in_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                batch_np[j, 0] = g
                batch_np[j, 1] = g
                batch_np[j, 2] = g
            batch_np = (batch_np - mean) / std
            feats = model(torch.from_numpy(batch_np)).numpy().astype(np.float32)
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats /= np.maximum(norms, 1e-8)
            emb_chunks.append(feats)
            if end % 640 == 0 or end == n:
                log(f"  embedded {end}/{n}")

    emb = np.concatenate(emb_chunks, axis=0)
    del model, emb_chunks
    gc.collect()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(cache_csv, index=False)
    np.savez_compressed(
        cache_npz,
        phash=phash,
        phash_hflip=phash_hf,
        dhash=dhash,
        dhash_hflip=dhash_hf,
        ncc_vec=ncc_vec,
        emb=emb,
    )
    log(f"Saved feature cache to {cache_npz.name} (emb shape {emb.shape})")
    return {
        "meta": meta_df,
        "phash": phash,
        "phash_hflip": phash_hf,
        "dhash": dhash,
        "dhash_hflip": dhash_hf,
        "ncc_vec": ncc_vec,
        "emb": emb,
    }


def connected_components_from_edges(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(u.tolist(), v.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def exact_group_stats(meta: pd.DataFrame, col: str) -> dict:
    groups = meta.groupby(col).indices
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    splits = meta["split"].values
    strata = meta["stratum"].values
    n_train_dup, n_test_dup, n_cross_groups, n_cross_test, n_cross_stratum = 0, 0, 0, 0, 0
    for idxs in multi.values():
        sp = splits[idxs]
        tr = int((sp == "train").sum())
        te = int((sp == "test").sum())
        if tr > 1:
            n_train_dup += tr - 1
        if te > 1:
            n_test_dup += te - 1
        if tr > 0 and te > 0:
            n_cross_groups += 1
            n_cross_test += te
        if len(set(strata[idxs])) > 1:
            n_cross_stratum += 1
    return {
        "n_multi_groups": len(multi),
        "total_images_in_multi_groups": int(sum(len(v) for v in multi.values())),
        "redundant_within_train": n_train_dup,
        "redundant_within_test": n_test_dup,
        "cross_split_groups": n_cross_groups,
        "test_images_matching_train": n_cross_test,
        "cross_stratum_groups": n_cross_stratum,
    }


def save_pair_contact_sheet(
    pairs_by_bin: list[tuple[str, list[tuple[int, int, str]]]],
    meta: pd.DataFrame,
    out_path: Path,
    title: str,
    max_per_bin: int = 5,
) -> None:
    """Plot side-by-side image pairs, one row per similarity bin."""
    active = [(lbl, ps[:max_per_bin]) for lbl, ps in pairs_by_bin if len(ps) > 0]
    if not active:
        return
    n_rows = len(active)
    n_cols = max(len(ps) for _, ps in active)
    fig, axes = plt.subplots(n_rows, n_cols * 2, figsize=(2.1 * n_cols * 2, 2.5 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols * 2 == 1:
        axes = axes[:, None]

    for r, (bin_lbl, ps) in enumerate(active):
        for c in range(n_cols):
            ax_a = axes[r, 2 * c]
            ax_b = axes[r, 2 * c + 1]
            ax_a.axis("off")
            ax_b.axis("off")
            if c < len(ps):
                i, j, desc = ps[c]
                im_a = cv2.imread(meta["img_path"].iloc[i], cv2.IMREAD_GRAYSCALE)
                im_b = cv2.imread(meta["img_path"].iloc[j], cv2.IMREAD_GRAYSCALE)
                ax_a.imshow(cv2.resize(im_a, (160, 160)), cmap="gray")
                ax_b.imshow(cv2.resize(im_b, (160, 160)), cmap="gray")
                sa = f"{meta['split'].iloc[i][:2]}:{meta['sample_id'].iloc[i]} ({meta['stratum'].iloc[i]})"
                sb = f"{meta['split'].iloc[j][:2]}:{meta['sample_id'].iloc[j]} ({meta['stratum'].iloc[j]})"
                ax_a.set_title(sa, fontsize=7, pad=2)
                ax_b.set_title(f"{sb}\n{desc}", fontsize=6.5, pad=2)
        axes[r, 0].text(
            -0.12, 0.5, bin_lbl, transform=axes[r, 0].transAxes,
            fontsize=8.5, fontweight="bold", va="center", ha="right", rotation=90,
        )

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.04, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_cluster_contact_sheet(
    clusters: list[tuple[str, list[int]]],
    meta: pd.DataFrame,
    out_path: Path,
    title: str,
    max_imgs: int = 8,
) -> None:
    if not clusters:
        return
    n_rows = len(clusters)
    fig, axes = plt.subplots(n_rows, max_imgs, figsize=(2.1 * max_imgs, 2.4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    for r, (cl_lbl, idxs) in enumerate(clusters):
        for c in range(max_imgs):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idxs):
                idx = idxs[c]
                im = cv2.imread(meta["img_path"].iloc[idx], cv2.IMREAD_GRAYSCALE)
                ax.imshow(cv2.resize(im, (160, 160)), cmap="gray")
                sp = meta["split"].iloc[idx]
                col = "red" if sp == "test" else "black"
                ax.set_title(
                    f"{sp[:2]}:{meta['sample_id'].iloc[idx]} ({meta['stratum'].iloc[idx]})",
                    fontsize=7, color=col, pad=2,
                )
        axes[r, 0].text(
            -0.1, 0.5, cl_lbl, transform=axes[r, 0].transAxes,
            fontsize=8, fontweight="bold", va="center", ha="right", rotation=90,
        )
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.05, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def cluster_summary(labels: np.ndarray, meta: pd.DataFrame) -> dict:
    splits = meta["split"].values
    strata = meta["stratum"].values
    is_tr = splits == "train"
    is_te = splits == "test"

    by_cl = defaultdict(list)
    for idx, cl in enumerate(labels):
        by_cl[int(cl)].append(idx)

    sizes = np.array([len(v) for v in by_cl.values()], dtype=np.int32)
    tr_clusters = set(labels[is_tr].tolist())
    te_clusters = set(labels[is_te].tolist())
    shared = tr_clusters & te_clusters

    te_in_shared = int(sum(1 for cl in labels[is_te] if cl in shared))
    tr_in_shared = int(sum(1 for cl in labels[is_tr] if cl in shared))
    tr_sizes = np.array([sum(1 for i in v if is_tr[i]) for v in by_cl.values() if any(is_tr[i] for i in v)])
    cross_stratum = sum(1 for v in by_cl.values() if len(set(strata[v])) > 1)

    # Check StratifiedGroupKFold balance on train
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx = np.where(is_tr)[0]
    fold_sizes = []
    if len(tr_clusters) >= 5:
        for _, val_i in sgkf.split(tr_idx, strata[tr_idx], labels[tr_idx]):
            fold_sizes.append(int(len(val_i)))

    return {
        "n_clusters_all": int(len(by_cl)),
        "n_clusters_train": int(len(tr_clusters)),
        "n_clusters_test": int(len(te_clusters)),
        "size_mean": float(sizes.mean()),
        "size_median": float(np.median(sizes)),
        "size_p90": float(np.percentile(sizes, 90)),
        "size_max": int(sizes.max()),
        "train_size_max": int(tr_sizes.max()) if len(tr_sizes) else 0,
        "shared_clusters": int(len(shared)),
        "test_in_shared_count": te_in_shared,
        "test_in_shared_pct": float(100.0 * te_in_shared / is_te.sum()),
        "train_in_shared_count": tr_in_shared,
        "train_in_shared_pct": float(100.0 * tr_in_shared / is_tr.sum()),
        "cross_stratum_clusters": int(cross_stratum),
        "train_sgkf5_fold_sizes": fold_sizes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_large_100.ra_in1k")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    df = collect_metadata()
    log(f"Found {len(df)} images: train={(df['split']=='train').sum()}, test={(df['split']=='test').sum()}")

    feat = extract_features(df, args.backbone, args.batch_size, args.force)
    meta = feat["meta"]
    n = len(meta)
    is_tr = (meta["split"] == "train").values
    is_te = (meta["split"] == "test").values
    tr_idx = np.where(is_tr)[0]
    te_idx = np.where(is_te)[0]
    strata = meta["stratum"].values
    n_tr, n_te = int(is_tr.sum()), int(is_te.sum())

    report: dict = {
        "n_total": n,
        "n_train": n_tr,
        "n_test": n_te,
        "backbone": args.backbone,
        "exact_sha256": exact_group_stats(meta, "sha256"),
        "exact_pixel_md5": exact_group_stats(meta, "pixel_md5"),
    }

    # ---------------- Layer 1: pHash & dHash ----------------
    log("Layer 1: computing pairwise pHash & dHash Hamming matrices...")
    ph_dist = hamming_matrix_u64(feat["phash"])
    ph_hf_dist = hamming_matrix_u64(feat["phash"], feat["phash_hflip"])
    ph_min = np.minimum(ph_dist, ph_hf_dist)
    np.fill_diagonal(ph_dist, 64)
    np.fill_diagonal(ph_min, 64)
    del ph_hf_dist

    dh_dist = hamming_matrix_u64(feat["dhash"])
    dh_hf_dist = hamming_matrix_u64(feat["dhash"], feat["dhash_hflip"])
    dh_min = np.minimum(dh_dist, dh_hf_dist)
    np.fill_diagonal(dh_dist, 64)
    np.fill_diagonal(dh_min, 64)
    del dh_hf_dist

    # Cross-split & within-split nearest-neighbor Hamming distances
    te_best_ph = ph_dist[np.ix_(te_idx, tr_idx)].min(axis=1)
    te_best_ph_hf = ph_min[np.ix_(te_idx, tr_idx)].min(axis=1)
    tr_best_ph = ph_dist[np.ix_(tr_idx, tr_idx)].min(axis=1)
    te_within_ph = ph_dist[np.ix_(te_idx, te_idx)].min(axis=1)

    te_best_dh = dh_dist[np.ix_(te_idx, tr_idx)].min(axis=1)
    te_best_dh_hf = dh_min[np.ix_(te_idx, tr_idx)].min(axis=1)
    tr_best_dh = dh_dist[np.ix_(tr_idx, tr_idx)].min(axis=1)

    phash_table = []
    for thr in (0, 2, 4, 6, 8, 10, 12, 16):
        u, v = np.where(np.triu(ph_dist <= thr, k=1))
        n_pairs_tr = int((is_tr[u] & is_tr[v]).sum())
        n_pairs_te = int((is_te[u] & is_te[v]).sum())
        n_pairs_cr = int(((is_tr[u] & is_te[v]) | (is_te[u] & is_tr[v])).sum())
        n_pairs_diff_stratum = int((strata[u] != strata[v]).sum())
        # Connected components
        cc = connected_components_from_edges(n, u, v)
        cs = cluster_summary(cc, meta)
        phash_table.append({
            "hamming_le": thr,
            "pairs_within_train": n_pairs_tr,
            "pairs_within_test": n_pairs_te,
            "pairs_cross_split": n_pairs_cr,
            "pairs_diff_stratum": n_pairs_diff_stratum,
            "train_has_nn_pct": float(100.0 * (tr_best_ph <= thr).mean()),
            "test_has_within_nn_pct": float(100.0 * (te_within_ph <= thr).mean()),
            "test_matches_train_count": int((te_best_ph <= thr).sum()),
            "test_matches_train_pct": float(100.0 * (te_best_ph <= thr).mean()),
            "test_matches_train_hflip_count": int((te_best_ph_hf <= thr).sum()),
            "test_matches_train_hflip_pct": float(100.0 * (te_best_ph_hf <= thr).mean()),
            "cc_n_clusters": cs["n_clusters_all"],
            "cc_max_cluster": cs["size_max"],
            "cc_test_in_shared_pct": cs["test_in_shared_pct"],
        })
    report["phash_sweep"] = phash_table

    dhash_table = []
    for thr in (0, 2, 4, 6, 8, 10, 12):
        dhash_table.append({
            "hamming_le": thr,
            "train_has_nn_pct": float(100.0 * (tr_best_dh <= thr).mean()),
            "test_matches_train_count": int((te_best_dh <= thr).sum()),
            "test_matches_train_pct": float(100.0 * (te_best_dh <= thr).mean()),
            "test_matches_train_hflip_count": int((te_best_dh_hf <= thr).sum()),
            "test_matches_train_hflip_pct": float(100.0 * (te_best_dh_hf <= thr).mean()),
        })
    report["dhash_sweep"] = dhash_table

    # Keep small arrays for contact sheets, free dhash matrices
    ph_te_tr = ph_dist[np.ix_(te_idx, tr_idx)].copy()
    del dh_dist, dh_min, ph_min
    gc.collect()

    # ---------------- Layer 2a: 32x32 Spatial NCC ----------------
    log("Layer 2a: computing 32x32 spatial NCC matrix...")
    ncc_mat = feat["ncc_vec"] @ feat["ncc_vec"].T
    np.fill_diagonal(ncc_mat, -2.0)

    ncc_te_tr = ncc_mat[np.ix_(te_idx, tr_idx)].copy()
    te_best_ncc = ncc_te_tr.max(axis=1)
    te_best_ncc_j = ncc_te_tr.argmax(axis=1)
    tr_best_ncc = ncc_mat[np.ix_(tr_idx, tr_idx)].max(axis=1)

    ncc_table = []
    for thr in (0.99, 0.98, 0.96, 0.94, 0.92, 0.90, 0.85, 0.80):
        ncc_table.append({
            "ncc_ge": thr,
            "train_has_nn_pct": float(100.0 * (tr_best_ncc >= thr).mean()),
            "test_matches_train_count": int((te_best_ncc >= thr).sum()),
            "test_matches_train_pct": float(100.0 * (te_best_ncc >= thr).mean()),
        })
    report["ncc_sweep"] = ncc_table

    # Consecutive sample_id similarity check (NCC)
    consec_ncc, rand_ncc = [], []
    rng = np.random.default_rng(42)
    for (sp, st), grp in meta.groupby(["split", "stratum"]):
        g = grp.sort_values("sample_num")
        idxs = g.index.values
        nums = g["sample_num"].values
        for k in range(len(idxs) - 1):
            if nums[k + 1] == nums[k] + 1:
                consec_ncc.append(float(ncc_mat[idxs[k], idxs[k + 1]]))
        if len(idxs) >= 2:
            a = rng.choice(idxs, size=min(300, len(idxs)), replace=True)
            b = rng.choice(idxs, size=min(300, len(idxs)), replace=True)
            m = a != b
            rand_ncc.extend(ncc_mat[a[m], b[m]].tolist())

    del ncc_mat
    gc.collect()

    # ---------------- Layer 2b: Frozen Deep Embedding Cosine ----------------
    log(f"Layer 2b: computing deep embedding cosine matrix ({args.backbone})...")
    emb_mat = feat["emb"] @ feat["emb"].T
    np.clip(emb_mat, -1.0, 1.0, out=emb_mat)
    np.fill_diagonal(emb_mat, -2.0)

    emb_te_tr = emb_mat[np.ix_(te_idx, tr_idx)].copy()
    te_best_emb = emb_te_tr.max(axis=1)
    te_best_emb_j = emb_te_tr.argmax(axis=1)
    tr_best_emb = emb_mat[np.ix_(tr_idx, tr_idx)].max(axis=1)
    te_within_emb = emb_mat[np.ix_(te_idx, te_idx)].max(axis=1)

    # Also same-stratum mask for test->train best match
    same_strat_te_tr = strata[te_idx, None] == strata[None, tr_idx]
    emb_te_tr_same = np.where(same_strat_te_tr, emb_te_tr, -2.0)
    te_best_emb_same = emb_te_tr_same.max(axis=1)

    emb_table = []
    for thr in (0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80):
        emb_table.append({
            "cos_ge": thr,
            "train_has_nn_pct": float(100.0 * (tr_best_emb >= thr).mean()),
            "test_has_within_nn_pct": float(100.0 * (te_within_emb >= thr).mean()),
            "test_matches_train_count": int((te_best_emb >= thr).sum()),
            "test_matches_train_pct": float(100.0 * (te_best_emb >= thr).mean()),
            "test_matches_train_same_stratum_pct": float(100.0 * (te_best_emb_same >= thr).mean()),
        })
    report["emb_sweep"] = emb_table

    # Breakdown by tumor_type & plane at key thresholds
    by_tumor = {}
    for tt in sorted(meta["tumor_type"].unique()):
        m = (meta["tumor_type"].values[te_idx] == tt)
        by_tumor[tt] = {
            "n_test": int(m.sum()),
            "phash_le_8_pct": float(100.0 * (te_best_ph[m] <= 8).mean()),
            "ncc_ge_090_pct": float(100.0 * (te_best_ncc[m] >= 0.90).mean()),
            "emb_ge_090_pct": float(100.0 * (te_best_emb[m] >= 0.90).mean()),
            "emb_ge_088_pct": float(100.0 * (te_best_emb[m] >= 0.88).mean()),
            "emb_ge_085_pct": float(100.0 * (te_best_emb[m] >= 0.85).mean()),
            "emb_nn_median": float(np.median(te_best_emb[m])),
        }
    report["test_leakage_by_tumor_type"] = by_tumor

    # Consecutive sample_id similarity check (Embedding + pHash)
    consec_emb, rand_emb, consec_ph, rand_ph = [], [], [], []
    for (sp, st), grp in meta.groupby(["split", "stratum"]):
        g = grp.sort_values("sample_num")
        idxs = g.index.values
        nums = g["sample_num"].values
        for k in range(len(idxs) - 1):
            if nums[k + 1] == nums[k] + 1:
                consec_emb.append(float(emb_mat[idxs[k], idxs[k + 1]]))
                consec_ph.append(int(ph_dist[idxs[k], idxs[k + 1]]))
        if len(idxs) >= 2:
            a = rng.choice(idxs, size=min(300, len(idxs)), replace=True)
            b = rng.choice(idxs, size=min(300, len(idxs)), replace=True)
            m = a != b
            rand_emb.extend(emb_mat[a[m], b[m]].tolist())
            rand_ph.extend(ph_dist[a[m], b[m]].tolist())

    report["consecutive_id_check"] = {
        "n_consecutive_pairs": len(consec_emb),
        "consec_emb_mean": float(np.mean(consec_emb)),
        "consec_emb_median": float(np.median(consec_emb)),
        "consec_emb_ge_090_pct": float(100.0 * np.mean(np.array(consec_emb) >= 0.90)),
        "random_same_stratum_emb_mean": float(np.mean(rand_emb)),
        "random_same_stratum_emb_median": float(np.median(rand_emb)),
        "consec_ncc_mean": float(np.mean(consec_ncc)),
        "random_same_stratum_ncc_mean": float(np.mean(rand_ncc)),
        "consec_phash_mean": float(np.mean(consec_ph)),
        "random_same_stratum_phash_mean": float(np.mean(rand_ph)),
    }

    # ---------------- Clustering: CC vs Average-Linkage vs Complete-Linkage ----------------
    log("Running hierarchical clustering (average & complete linkage) + connected components...")
    # Build condensed distance vector (1 - cos) for SciPy linkage; cap at [0, 2]
    np.fill_diagonal(emb_mat, 1.0)
    dist_mat = np.clip(1.0 - emb_mat, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    # Force symmetry in float64 for squareform
    dist_cond = squareform(0.5 * (dist_mat + dist_mat.T), checks=False)

    Z_avg = linkage(dist_cond, method="average")
    Z_cmp = linkage(dist_cond, method="complete")

    # Also within-stratum average-linkage (prevents merging different tumor/plane)
    clustering_rows = []
    saved_example_labels = None
    for thr in (0.95, 0.92, 0.90, 0.88, 0.85, 0.82):
        d_thr = 1.0 - thr
        # 1. Connected components
        u, v = np.where(np.triu(emb_mat >= thr, k=1))
        lbl_cc = connected_components_from_edges(n, u, v)
        s_cc = cluster_summary(lbl_cc, meta)
        clustering_rows.append({"method": "connected_components", "cos_thr": thr, **s_cc})

        # 2. Average linkage (global)
        lbl_avg = fcluster(Z_avg, t=d_thr, criterion="distance") - 1
        s_avg = cluster_summary(lbl_avg, meta)
        clustering_rows.append({"method": "average_linkage", "cos_thr": thr, **s_avg})
        if thr == 0.88:
            saved_example_labels = lbl_avg

        # 3. Complete linkage (global)
        lbl_cmp = fcluster(Z_cmp, t=d_thr, criterion="distance") - 1
        s_cmp = cluster_summary(lbl_cmp, meta)
        clustering_rows.append({"method": "complete_linkage", "cos_thr": thr, **s_cmp})

    # Stratum-restricted average linkage at key thresholds
    for thr in (0.92, 0.90, 0.88, 0.85):
        d_thr = 1.0 - thr
        lbl_str = np.zeros(n, dtype=np.int32)
        offset = 0
        for st in sorted(meta["stratum"].unique()):
            idxs = np.where(strata == st)[0]
            sub = dist_mat[np.ix_(idxs, idxs)]
            sub = 0.5 * (sub + sub.T)
            np.fill_diagonal(sub, 0.0)
            z_sub = linkage(squareform(sub, checks=False), method="average")
            cl = fcluster(z_sub, t=d_thr, criterion="distance") - 1
            lbl_str[idxs] = cl + offset
            offset += int(cl.max()) + 1
        s_str = cluster_summary(lbl_str, meta)
        clustering_rows.append({"method": "average_linkage_same_stratum", "cos_thr": thr, **s_str})

    report["clustering_sweep"] = clustering_rows

    # ---------------- Contact sheets for visual threshold calibration ----------------
    log("Generating visual calibration contact sheets...")
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Test->Train best matches binned by deep embedding cosine
    emb_bins = [
        ("cos 0.95-1.00", 0.95, 1.01),
        ("cos 0.92-0.95", 0.92, 0.95),
        ("cos 0.89-0.92", 0.89, 0.92),
        ("cos 0.86-0.89", 0.86, 0.89),
        ("cos 0.82-0.86", 0.82, 0.86),
        ("cos 0.75-0.82", 0.75, 0.82),
    ]
    pairs_emb = []
    for lbl, lo, hi in emb_bins:
        cand = np.where((te_best_emb >= lo) & (te_best_emb < hi))[0]
        rng.shuffle(cand)
        ps = []
        for c_i in cand[:5]:
            ti = int(te_idx[c_i])
            tj = int(tr_idx[te_best_emb_j[c_i]])
            desc = f"cos={te_best_emb[c_i]:.3f} ncc={ncc_te_tr[c_i, te_best_emb_j[c_i]]:.2f} pH={ph_te_tr[c_i, te_best_emb_j[c_i]]}"
            ps.append((ti, tj, desc))
        pairs_emb.append((lbl, ps))
    save_pair_contact_sheet(
        pairs_emb, meta, SHEETS_DIR / "pairs_test_vs_train_emb_cos.png",
        f"Test vs. nearest Train match by {args.backbone} cosine similarity",
    )

    # 2. Test->Train best matches binned by pHash Hamming distance
    te_best_ph_j = ph_te_tr.argmin(axis=1)
    ph_bins = [
        ("pHash = 0", 0, 0),
        ("pHash 1-4", 1, 4),
        ("pHash 5-8", 5, 8),
        ("pHash 9-12", 9, 12),
        ("pHash 13-16", 13, 16),
    ]
    pairs_ph = []
    for lbl, lo, hi in ph_bins:
        cand = np.where((te_best_ph >= lo) & (te_best_ph <= hi))[0]
        rng.shuffle(cand)
        ps = []
        for c_i in cand[:5]:
            ti = int(te_idx[c_i])
            tj = int(tr_idx[te_best_ph_j[c_i]])
            desc = f"pH={te_best_ph[c_i]} cos={emb_te_tr[c_i, te_best_ph_j[c_i]]:.3f} ncc={ncc_te_tr[c_i, te_best_ph_j[c_i]]:.2f}"
            ps.append((ti, tj, desc))
        pairs_ph.append((lbl, ps))
    save_pair_contact_sheet(
        pairs_ph, meta, SHEETS_DIR / "pairs_test_vs_train_phash.png",
        "Test vs. nearest Train match by pHash Hamming distance",
    )

    # 3. Test->Train best matches binned by 32x32 spatial NCC
    ncc_bins = [
        ("NCC 0.96-1.00", 0.96, 1.01),
        ("NCC 0.92-0.96", 0.92, 0.96),
        ("NCC 0.88-0.92", 0.88, 0.92),
        ("NCC 0.82-0.88", 0.82, 0.88),
    ]
    pairs_ncc = []
    for lbl, lo, hi in ncc_bins:
        cand = np.where((te_best_ncc >= lo) & (te_best_ncc < hi))[0]
        rng.shuffle(cand)
        ps = []
        for c_i in cand[:5]:
            ti = int(te_idx[c_i])
            tj = int(tr_idx[te_best_ncc_j[c_i]])
            desc = f"ncc={te_best_ncc[c_i]:.3f} cos={emb_te_tr[c_i, te_best_ncc_j[c_i]]:.3f} pH={ph_te_tr[c_i, te_best_ncc_j[c_i]]}"
            ps.append((ti, tj, desc))
        pairs_ncc.append((lbl, ps))
    save_pair_contact_sheet(
        pairs_ncc, meta, SHEETS_DIR / "pairs_test_vs_train_ncc.png",
        "Test vs. nearest Train match by 32x32 spatial NCC",
    )

    # 4. Example multi-slice clusters crossing train & test (average linkage cos>=0.88)
    if saved_example_labels is not None:
        by_cl = defaultdict(list)
        for idx, cl in enumerate(saved_example_labels):
            by_cl[int(cl)].append(idx)
        mixed_cls = [
            (cl, idxs) for cl, idxs in by_cl.items()
            if 5 <= len(idxs) <= 18
            and any(is_tr[i] for i in idxs)
            and any(is_te[i] for i in idxs)
        ]
        mixed_cls.sort(key=lambda x: -len(x[1]))
        pick_cls = []
        for cl, idxs in mixed_cls[:6]:
            # Put test slices first so red titles are visible
            idxs_sorted = sorted(idxs, key=lambda i: (0 if is_te[i] else 1, meta["sample_num"].iloc[i]))
            n_t = sum(1 for i in idxs if is_te[i])
            pick_cls.append((f"cl {cl}\n(n={len(idxs)}, te={n_t})", idxs_sorted))
        save_cluster_contact_sheet(
            pick_cls, meta, SHEETS_DIR / "sample_mixed_clusters_avg088.png",
            "Example mixed Train+Test clusters (average linkage, cos >= 0.88; red = test)",
        )

    # Save JSON + Markdown report
    (OUT_DIR / "screening_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, OUT_DIR / "screening_report.md")
    log(f"Done in {time.time() - t0:.1f}s -> {OUT_DIR / 'screening_report.md'}")


def write_markdown_report(r: dict, path: Path) -> None:
    L = [
        "# BRISC Duplicate & Patient-Proxy Screening Report (Isu 1 / R6)",
        "",
        f"- **Images:** {r['n_total']} total ({r['n_train']} train, {r['n_test']} test)",
        f"- **Embedding backbone:** `{r['backbone']}` (frozen ImageNet weights)",
        "",
        "## 1. Exact duplicates",
        "",
        "| Check | Multi-image groups | Images in groups | Redundant in train | Redundant in test | Cross-split groups | Test imgs matching train | Cross-stratum groups |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, key in (("Exact bytes (SHA-256)", "exact_sha256"), ("Exact decoded pixels (MD5)", "exact_pixel_md5")):
        s = r[key]
        L.append(
            f"| {name} | {s['n_multi_groups']} | {s['total_images_in_multi_groups']} | "
            f"{s['redundant_within_train']} | {s['redundant_within_test']} | "
            f"{s['cross_split_groups']} | {s['test_images_matching_train']} | {s['cross_stratum_groups']} |"
        )

    L += [
        "",
        "## 2. Perceptual hash sweep (64-bit pHash)",
        "",
        "| Hamming <= | Pairs in train | Pairs in test | Pairs cross-split | Diff stratum | Train has NN (%) | Test has within-NN (%) | Test matches train (n / %) | +HFlip (n / %) | CC clusters | CC max size | CC test in shared (%) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in r["phash_sweep"]:
        L.append(
            f"| {row['hamming_le']} | {row['pairs_within_train']} | {row['pairs_within_test']} | "
            f"{row['pairs_cross_split']} | {row['pairs_diff_stratum']} | {row['train_has_nn_pct']:.1f}% | "
            f"{row['test_has_within_nn_pct']:.1f}% | {row['test_matches_train_count']} ({row['test_matches_train_pct']:.1f}%) | "
            f"{row['test_matches_train_hflip_count']} ({row['test_matches_train_hflip_pct']:.1f}%) | "
            f"{row['cc_n_clusters']} | {row['cc_max_cluster']} | {row['cc_test_in_shared_pct']:.1f}% |"
        )

    L += [
        "",
        "## 3. dHash sweep (64-bit)",
        "",
        "| Hamming <= | Train has NN (%) | Test matches train (n / %) | +HFlip (n / %) |",
        "|---|---|---|---|",
    ]
    for row in r["dhash_sweep"]:
        L.append(
            f"| {row['hamming_le']} | {row['train_has_nn_pct']:.1f}% | "
            f"{row['test_matches_train_count']} ({row['test_matches_train_pct']:.1f}%) | "
            f"{row['test_matches_train_hflip_count']} ({row['test_matches_train_hflip_pct']:.1f}%) |"
        )

    L += [
        "",
        "## 4. 32x32 spatial NCC sweep",
        "",
        "| NCC >= | Train has NN (%) | Test matches train (n / %) |",
        "|---|---|---|",
    ]
    for row in r["ncc_sweep"]:
        L.append(
            f"| {row['ncc_ge']:.2f} | {row['train_has_nn_pct']:.1f}% | "
            f"{row['test_matches_train_count']} ({row['test_matches_train_pct']:.1f}%) |"
        )

    L += [
        "",
        f"## 5. Deep embedding cosine sweep (`{r['backbone']}`)",
        "",
        "| Cos >= | Train has NN (%) | Test has within-NN (%) | Test matches train (n / %) | Same stratum (%) |",
        "|---|---|---|---|---|",
    ]
    for row in r["emb_sweep"]:
        L.append(
            f"| {row['cos_ge']:.2f} | {row['train_has_nn_pct']:.1f}% | {row['test_has_within_nn_pct']:.1f}% | "
            f"{row['test_matches_train_count']} ({row['test_matches_train_pct']:.1f}%) | "
            f"{row['test_matches_train_same_stratum_pct']:.1f}% |"
        )

    L += [
        "",
        "## 6. Test-to-train nearest-neighbor breakdown by tumor type",
        "",
        "| Tumor | n_test | pHash <= 8 | NCC >= 0.90 | Emb >= 0.90 | Emb >= 0.88 | Emb >= 0.85 | Median NN cos |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tt, d in r["test_leakage_by_tumor_type"].items():
        L.append(
            f"| {tt} | {d['n_test']} | {d['phash_le_8_pct']:.1f}% | {d['ncc_ge_090_pct']:.1f}% | "
            f"{d['emb_ge_090_pct']:.1f}% | {d['emb_ge_088_pct']:.1f}% | {d['emb_ge_085_pct']:.1f}% | "
            f"{d['emb_nn_median']:.3f} |"
        )

    c = r["consecutive_id_check"]
    L += [
        "",
        "## 7. Consecutive `sample_id` ordering check",
        "",
        f"- Consecutive same-stratum pairs checked: **{c['n_consecutive_pairs']}**",
        f"- Embedding cosine: consecutive mean **{c['consec_emb_mean']:.3f}** (median {c['consec_emb_median']:.3f}, ≥0.90: {c['consec_emb_ge_090_pct']:.1f}%) vs random same-stratum mean **{c['random_same_stratum_emb_mean']:.3f}** (median {c['random_same_stratum_emb_median']:.3f})",
        f"- 32x32 NCC: consecutive mean **{c['consec_ncc_mean']:.3f}** vs random **{c['random_same_stratum_ncc_mean']:.3f}**",
        f"- pHash Hamming: consecutive mean **{c['consec_phash_mean']:.2f}** vs random **{c['random_same_stratum_phash_mean']:.2f}**",
        "",
        "## 8. Clustering comparison (chaining & train-test overlap)",
        "",
        "| Method | Cos thr | Clusters (all / tr / te) | Size mean / med / p90 / max | Shared clusters | Test in shared (n / %) | Cross-stratum cl. | Train SGKF-5 fold sizes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in r["clustering_sweep"]:
        L.append(
            f"| {row['method']} | {row['cos_thr']:.2f} | "
            f"{row['n_clusters_all']} / {row['n_clusters_train']} / {row['n_clusters_test']} | "
            f"{row['size_mean']:.1f} / {row['size_median']:.0f} / {row['size_p90']:.0f} / {row['size_max']} | "
            f"{row['shared_clusters']} | {row['test_in_shared_count']} ({row['test_in_shared_pct']:.1f}%) | "
            f"{row['cross_stratum_clusters']} | {row['train_sgkf5_fold_sizes']} |"
        )

    L += [
        "",
        "## 9. Visual calibration contact sheets",
        "",
        "- `contact_sheets/pairs_test_vs_train_emb_cos.png`",
        "- `contact_sheets/pairs_test_vs_train_phash.png`",
        "- `contact_sheets/pairs_test_vs_train_ncc.png`",
        "- `contact_sheets/sample_mixed_clusters_avg088.png`",
    ]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
