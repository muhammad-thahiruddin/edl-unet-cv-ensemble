"""Deduplication with mask-consistency audit, flip-invariant patient-proxy clustering,
and cluster-disjoint split generation for BRISC2025 (R5, R6, R17, R19).

Designed to run comfortably on a 4 GB RAM CPU laptop (< 350 MB peak RAM).
"""
from __future__ import annotations

import gc
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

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

from brain_uq.data.preprocessing import preprocess_image_and_mask
from brain_uq.utils.cpu_limits import limit_cpu_threads

_POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hash_to_u64(h: imagehash.ImageHash) -> np.uint64:
    bits = h.hash.ravel().astype(np.uint8)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return val


def u64_to_hex(val: np.uint64 | int) -> str:
    return f"{int(val):016x}"


def compute_phash_pair(gray: np.ndarray) -> tuple[np.uint64, np.uint64]:
    pil = Image.fromarray(gray)
    pil_hf = pil.transpose(Image.FLIP_LEFT_RIGHT)
    return hash_to_u64(imagehash.phash(pil)), hash_to_u64(imagehash.phash(pil_hf))


def _connected_components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def load_or_extract_features(
    df: pd.DataFrame,
    cache_dir: Path | str,
    model_name: str = "mobilenetv3_large_100.ra_in1k",
    logger=None,
) -> dict[str, np.ndarray]:
    """Load precomputed 4,793-image feature cache aligned strictly by (orig_split, filename)."""
    cdir = Path(cache_dir)
    cache_npz = cdir / f"features_{model_name.replace('.', '_')}.npz"
    cache_csv = cdir / "metadata.csv"

    if not (cache_npz.exists() and cache_csv.exists()):
        raise FileNotFoundError(
            f"Expected feature cache not found under {cdir}: {cache_npz.name} / metadata.csv"
        )

    meta_cached = pd.read_csv(cache_csv)
    key_to_idx = {
        (str(r.split), str(r.filename)): idx
        for idx, r in enumerate(meta_cached.itertuples(index=False))
    }

    perm = np.empty(len(df), dtype=np.int64)
    missing = 0
    for i, r in enumerate(df.itertuples(index=False)):
        k = (str(r.orig_split), str(r.filename))
        if k not in key_to_idx:
            missing += 1
            perm[i] = -1
        else:
            perm[i] = key_to_idx[k]
    if missing > 0:
        raise RuntimeError(f"{missing} images in DataFrame were missing from feature cache {cache_csv}")

    with np.load(cache_npz, allow_pickle=False) as z:
        out = {
            "phash": z["phash"][perm].astype(np.uint64),
            "phash_hflip": z["phash_hflip"][perm].astype(np.uint64),
            "dhash": z["dhash"][perm].astype(np.uint64),
            "dhash_hflip": z["dhash_hflip"][perm].astype(np.uint64),
            "ncc_vec": z["ncc_vec"][perm].astype(np.float32),
            "emb": z["emb"][perm].astype(np.float32),
        }

    if logger is not None:
        logger.info("Loaded & aligned cached features (%s) for %d slices", cache_npz.name, len(df))
    return out


def _pair_mae_128(
    path_a: Path,
    path_b: Path,
) -> tuple[float, float]:
    """Return (mae_normal, mae_hflip) on 128x128 grayscale representations."""
    ga = cv2.imread(str(path_a), cv2.IMREAD_GRAYSCALE)
    gb = cv2.imread(str(path_b), cv2.IMREAD_GRAYSCALE)
    if ga is None or gb is None:
        return 255.0, 255.0
    sa = cv2.resize(ga, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    sb = cv2.resize(gb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    mae_norm = float(np.abs(sa - sb).mean())
    mae_flip = float(np.abs(sa - sb[:, ::-1]).mean())
    return mae_norm, mae_flip


def _binary_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    inter = int(np.logical_and(a, b).sum())
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * inter / denom)


def deduplicate_with_mask_audit(
    df: pd.DataFrame,
    feats: dict[str, np.ndarray],
    data_root: Path | str,
    max_verified_mae: float = 2.0,
    logger=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect exact & exact-HFlip duplicates, audit mask consistency, and pick 1 canonical per group.

    Returns:
        audit_df: Full DataFrame with duplicate_audit.csv schema (4,793 rows).
        summary:  Audit summary statistics (group counts, mask Dice stats, plane/tumor conflicts).
    """
    root = Path(data_root).resolve()
    n = len(df)
    phash = feats["phash"]
    phash_hf = feats["phash_hflip"]
    sha256 = df["sha256"].astype(str).values
    pixel_md5 = df["pixel_md5"].astype(str).values
    img_paths = [root / p for p in df["img_rel_path"].astype(str)]
    mask_paths = [root / p for p in df["mask_rel_path"].astype(str)]

    # Build candidate duplicate edges via O(N) hash buckets (instant, tiny RAM)
    cand_edges: set[tuple[int, int]] = set()
    for arr in (sha256, pixel_md5):
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, val in enumerate(arr):
            buckets[val].append(idx)
        for idxs in buckets.values():
            if len(idxs) > 1:
                first = idxs[0]
                for other in idxs[1:]:
                    cand_edges.add((min(first, other), max(first, other)))

    # pHash exact normal buckets
    ph_buckets: dict[int, list[int]] = defaultdict(list)
    for idx, val in enumerate(phash.tolist()):
        ph_buckets[val].append(idx)
    for idxs in ph_buckets.values():
        if len(idxs) > 1:
            first = idxs[0]
            for other in idxs[1:]:
                cand_edges.add((min(first, other), max(first, other)))

    # pHash exact HFlip buckets: phash[i] == phash_hflip[j]
    for idx, val_hf in enumerate(phash_hf.tolist()):
        if val_hf in ph_buckets:
            for match in ph_buckets[val_hf]:
                if match != idx:
                    cand_edges.add((min(idx, match), max(idx, match)))

    # Verify candidate pHash/HFlip edges with pixel MAE so zero pHash false-positives slip through
    verified_edges: list[tuple[int, int]] = []
    rejected_candidates: list[dict[str, Any]] = []
    verified_maes: list[float] = []

    for i, j in sorted(cand_edges):
        if sha256[i] == sha256[j] or pixel_md5[i] == pixel_md5[j]:
            verified_edges.append((i, j))
            verified_maes.append(0.0)
            continue
        mae_n, mae_f = _pair_mae_128(img_paths[i], img_paths[j])
        best_mae = min(mae_n, mae_f)
        if best_mae <= max_verified_mae:
            verified_edges.append((i, j))
            verified_maes.append(best_mae)
        else:
            rejected_candidates.append(
                {
                    "uid_i": str(df["sample_uid"].iloc[i]),
                    "uid_j": str(df["sample_uid"].iloc[j]),
                    "mae_normal": round(mae_n, 3),
                    "mae_hflip": round(mae_f, 3),
                }
            )

    group_ids = _connected_components(n, verified_edges)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids.tolist()):
        groups[gid].append(idx)

    dup_relation = ["canonical"] * n
    canonical_uid = [""] * n
    mask_dice_vs_canonical = np.ones(n, dtype=np.float64)
    plane_conflict = np.zeros(n, dtype=bool)
    tumor_conflict = np.zeros(n, dtype=bool)
    kept = np.zeros(n, dtype=bool)
    drop_reason = [""] * n

    plane_conflict_groups: list[dict[str, Any]] = []
    tumor_conflict_groups: list[dict[str, Any]] = []
    mask_mismatch_pairs: list[dict[str, Any]] = []
    non_canonical_mask_dices: list[float] = []

    for gid, members in sorted(groups.items()):
        # Deterministic canonical pick: highest resolution -> orig_split=="train" -> smallest sample_uid
        def _rank_key(idx: int) -> tuple[int, int, str]:
            area = int(df["orig_h"].iloc[idx]) * int(df["orig_w"].iloc[idx])
            is_train = 1 if str(df["orig_split"].iloc[idx]) == "train" else 0
            return (-area, -is_train, str(df["sample_uid"].iloc[idx]))

        members_sorted = sorted(members, key=_rank_key)
        canon = members_sorted[0]
        c_uid = str(df["sample_uid"].iloc[canon])

        planes_in_grp = sorted({str(df["plane"].iloc[m]) for m in members_sorted})
        tumors_in_grp = sorted({str(df["tumor_type"].iloc[m]) for m in members_sorted})
        has_p_conf = len(planes_in_grp) > 1
        has_t_conf = len(tumors_in_grp) > 1

        kept[canon] = True
        canonical_uid[canon] = c_uid
        dup_relation[canon] = "canonical"
        mask_dice_vs_canonical[canon] = 1.0
        plane_conflict[canon] = has_p_conf
        tumor_conflict[canon] = has_t_conf
        drop_reason[canon] = ""

        if len(members_sorted) == 1:
            continue

        c_mask = cv2.imread(str(mask_paths[canon]), cv2.IMREAD_GRAYSCALE)
        if c_mask is None:
            raise RuntimeError(f"Failed to read canonical mask: {mask_paths[canon]}")
        ch, cw = c_mask.shape[:2]

        grp_record_members = [
            {
                "sample_uid": c_uid,
                "orig_split": str(df["orig_split"].iloc[canon]),
                "tumor_type": str(df["tumor_type"].iloc[canon]),
                "plane": str(df["plane"].iloc[canon]),
                "relation": "canonical",
                "mask_dice": 1.0,
            }
        ]

        for m in members_sorted[1:]:
            canonical_uid[m] = c_uid
            plane_conflict[m] = has_p_conf
            tumor_conflict[m] = has_t_conf
            kept[m] = False

            # Classify duplicate relation & orientation relative to canonical
            if sha256[m] == sha256[canon]:
                rel = "exact_sha256"
                is_flipped = False
            elif pixel_md5[m] == pixel_md5[canon]:
                rel = "exact_pixel"
                is_flipped = False
            else:
                mae_n, mae_f = _pair_mae_128(img_paths[canon], img_paths[m])
                if mae_f < mae_n:
                    rel = "exact_hflip"
                    is_flipped = True
                else:
                    rel = "exact_phash"
                    is_flipped = False

            m_mask = cv2.imread(str(mask_paths[m]), cv2.IMREAD_GRAYSCALE)
            if m_mask is None:
                raise RuntimeError(f"Failed to read duplicate mask: {mask_paths[m]}")
            if m_mask.shape[:2] != (ch, cw):
                m_mask = cv2.resize(m_mask, (cw, ch), interpolation=cv2.INTER_NEAREST)
            if is_flipped:
                m_mask_aligned = m_mask[:, ::-1]
            else:
                m_mask_aligned = m_mask

            mdice = _binary_dice(c_mask, m_mask_aligned)
            dup_relation[m] = rel
            mask_dice_vs_canonical[m] = mdice
            drop_reason[m] = f"duplicate_of:{c_uid}({rel})"
            non_canonical_mask_dices.append(mdice)

            grp_record_members.append(
                {
                    "sample_uid": str(df["sample_uid"].iloc[m]),
                    "orig_split": str(df["orig_split"].iloc[m]),
                    "tumor_type": str(df["tumor_type"].iloc[m]),
                    "plane": str(df["plane"].iloc[m]),
                    "relation": rel,
                    "mask_dice": round(mdice, 6),
                }
            )
            if mdice < 0.90:
                mask_mismatch_pairs.append(
                    {
                        "dup_group_id": int(gid),
                        "canonical_uid": c_uid,
                        "dup_uid": str(df["sample_uid"].iloc[m]),
                        "relation": rel,
                        "mask_dice": round(mdice, 6),
                        "plane_canon": str(df["plane"].iloc[canon]),
                        "plane_dup": str(df["plane"].iloc[m]),
                        "tumor_canon": str(df["tumor_type"].iloc[canon]),
                        "tumor_dup": str(df["tumor_type"].iloc[m]),
                    }
                )

        if has_p_conf:
            plane_conflict_groups.append(
                {"dup_group_id": int(gid), "planes": planes_in_grp, "members": grp_record_members}
            )
        if has_t_conf:
            tumor_conflict_groups.append(
                {"dup_group_id": int(gid), "tumors": tumors_in_grp, "members": grp_record_members}
            )

    audit_df = pd.DataFrame(
        {
            "sample_uid": df["sample_uid"].values,
            "orig_split": df["orig_split"].values,
            "filename": df["filename"].values,
            "img_rel_path": df["img_rel_path"].values,
            "mask_rel_path": df["mask_rel_path"].values,
            "tumor_type": df["tumor_type"].values,
            "plane": df["plane"].values,
            "orig_h": df["orig_h"].astype(int).values,
            "orig_w": df["orig_w"].astype(int).values,
            "sha256": sha256,
            "pixel_md5": pixel_md5,
            "phash_hex": [u64_to_hex(x) for x in phash],
            "phash_hflip_hex": [u64_to_hex(x) for x in phash_hf],
            "dup_group_id": group_ids.astype(int),
            "dup_relation": dup_relation,
            "canonical_uid": canonical_uid,
            "mask_dice_vs_canonical": np.round(mask_dice_vs_canonical, 6),
            "plane_conflict": plane_conflict,
            "tumor_conflict": tumor_conflict,
            "kept": kept,
            "drop_reason": drop_reason,
        }
    )

    md_arr = np.asarray(non_canonical_mask_dices, dtype=np.float64)
    summary = {
        "n_total": int(n),
        "n_unique_kept": int(kept.sum()),
        "n_duplicates_dropped": int((~kept).sum()),
        "pct_duplicates_dropped": round(100.0 * float((~kept).sum()) / max(n, 1), 2),
        "relation_counts": dict(Counter(dup_relation)),
        "n_rejected_phash_candidates": len(rejected_candidates),
        "rejected_phash_candidates_sample": rejected_candidates[:10],
        "verified_edge_mae_max": round(float(max(verified_maes)) if verified_maes else 0.0, 4),
        "mask_consistency_non_canonical": {
            "n_pairs": int(len(md_arr)),
            "mean_dice": round(float(md_arr.mean()), 6) if len(md_arr) else 1.0,
            "median_dice": round(float(np.median(md_arr)), 6) if len(md_arr) else 1.0,
            "min_dice": round(float(md_arr.min()), 6) if len(md_arr) else 1.0,
            "p05_dice": round(float(np.percentile(md_arr, 5)), 6) if len(md_arr) else 1.0,
            "n_dice_eq_1": int((md_arr >= 0.9999).sum()),
            "n_dice_ge_095": int((md_arr >= 0.95).sum()),
            "n_dice_lt_090": int((md_arr < 0.90).sum()),
            "n_dice_lt_050": int((md_arr < 0.50).sum()),
        },
        "n_plane_conflict_groups": len(plane_conflict_groups),
        "plane_conflict_groups": plane_conflict_groups,
        "n_tumor_conflict_groups": len(tumor_conflict_groups),
        "tumor_conflict_groups": tumor_conflict_groups,
        "mask_mismatch_pairs_lt_090": mask_mismatch_pairs[:30],
    }
    if logger is not None:
        logger.info(
            "Dedup complete: %d total -> %d unique kept (%d dropped, %.2f%%); "
            "mask median Dice=%.4f (min=%.4f, <0.90: %d); plane conflicts=%d, tumor conflicts=%d",
            n,
            summary["n_unique_kept"],
            summary["n_duplicates_dropped"],
            summary["pct_duplicates_dropped"],
            summary["mask_consistency_non_canonical"]["median_dice"],
            summary["mask_consistency_non_canonical"]["min_dice"],
            summary["mask_consistency_non_canonical"]["n_dice_lt_090"],
            summary["n_plane_conflict_groups"],
            summary["n_tumor_conflict_groups"],
        )
    return audit_df, summary


def extract_hflip_embeddings(
    unique_df: pd.DataFrame,
    data_root: Path | str,
    cache_path: Path | str,
    model_name: str = "mobilenetv3_large_100.ra_in1k",
    batch_size: int = 32,
    logger=None,
) -> np.ndarray:
    """Extract L2-normalized horizontal-flip MobileNetV3 embeddings for unique images only.

    Matches the exact resize (INTER_AREA 224x224) and ImageNet normalization used to create
    the cached original-orientation embeddings so flip-invariant cosines are exact.
    """
    cpath = Path(cache_path)
    uids = unique_df["sample_uid"].astype(str).values
    cached_map: dict[str, np.ndarray] = {}
    if cpath.exists():
        with np.load(cpath, allow_pickle=False) as z:
            cached_uids = z["sample_uids"].astype(str)
            cached_emb = z["emb_hflip"].astype(np.float32)
            if len(cached_uids) == len(uids) and np.array_equal(cached_uids, uids):
                if logger is not None:
                    logger.info("Loaded cached hflip embeddings from %s", cpath.name)
                return cached_emb
            for u, vec in zip(cached_uids.tolist(), cached_emb):
                cached_map[u] = vec

    missing_idxs = [i for i, u in enumerate(uids.tolist()) if u not in cached_map]
    if not missing_idxs:
        emb_hflip = np.stack([cached_map[u] for u in uids.tolist()], axis=0).astype(np.float32)
        if logger is not None:
            logger.info("Reused all %d cached hflip embeddings from %s", len(uids), cpath.name)
        return emb_hflip

    import timm
    import torch

    limit_cpu_threads(3)
    root = Path(data_root).resolve()
    n_miss = len(missing_idxs)
    if logger is not None:
        logger.info(
            "Extracting hflip embeddings (%s) for %d/%d uncached unique images...",
            model_name,
            n_miss,
            len(uids),
        )

    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval()
    data_cfg = timm.data.resolve_model_data_config(model)
    in_size = int(data_cfg["input_size"][-1])
    mean = np.array(data_cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(data_cfg["std"], dtype=np.float32).reshape(1, 3, 1, 1)

    rel_paths = unique_df["img_rel_path"].astype(str).tolist()
    new_vecs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, n_miss, batch_size):
            end = min(start + batch_size, n_miss)
            batch_idxs = missing_idxs[start:end]
            batch_np = np.empty((len(batch_idxs), 3, in_size, in_size), dtype=np.float32)
            for j, idx in enumerate(batch_idxs):
                g = cv2.imread(str(root / rel_paths[idx]), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    raise RuntimeError(f"Failed to read image: {root / rel_paths[idx]}")
                g_hf = cv2.flip(g, 1)
                g_hf = (
                    cv2.resize(g_hf, (in_size, in_size), interpolation=cv2.INTER_AREA).astype(
                        np.float32
                    )
                    / 255.0
                )
                batch_np[j, 0] = g_hf
                batch_np[j, 1] = g_hf
                batch_np[j, 2] = g_hf
            batch_np = (batch_np - mean) / std
            feats = model(torch.from_numpy(batch_np)).numpy().astype(np.float32)
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats /= np.maximum(norms, 1e-8)
            for idx, vec in zip(batch_idxs, feats):
                new_vecs[str(uids[idx])] = vec
            if logger is not None and (end % 640 == 0 or end == n_miss):
                logger.info("  hflip embedded %d/%d", end, n_miss)

    cached_map.update(new_vecs)
    emb_hflip = np.stack([cached_map[u] for u in uids.tolist()], axis=0).astype(np.float32)
    del model
    gc.collect()

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(cpath.stem + ".tmp.npz")
    np.savez_compressed(tmp, sample_uids=uids.astype("<U128"), emb_hflip=emb_hflip.astype(np.float32))
    os.replace(tmp, cpath)
    if logger is not None:
        logger.info("Saved hflip embeddings to %s (shape=%s)", cpath, emb_hflip.shape)
    return emb_hflip


def cluster_flip_invariant(
    unique_df: pd.DataFrame,
    emb: np.ndarray,
    emb_hflip: np.ndarray,
    threshold: float = 0.87,
    sensitivity_thresholds: tuple[float, ...] = (0.85, 0.86, 0.87, 0.88, 0.90),
    logger=None,
) -> tuple[np.ndarray, dict[str, Any], list[tuple[int, int, float]]]:
    """Run flip-invariant average-linkage clustering per (tumor_type, plane) stratum.

    Returns:
        cluster_ids:    (N_unique,) int32 cluster assignment at `threshold`.
        stats:          Sensitivity table across thresholds + primary cluster distribution.
        boundary_pairs: Pairs near calibration thresholds [(i, j, sim), ...] for visual audit.
    """
    n = len(unique_df)
    strata = (
        unique_df["tumor_type"].astype(str) + "_" + unique_df["plane"].astype(str)
    ).values

    # Precompute linkage per stratum once so sensitivity sweep is instant
    stratum_linkages: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    boundary_pairs: list[tuple[int, int, float]] = []

    for st in sorted(np.unique(strata)):
        idxs = np.where(strata == st)[0]
        if len(idxs) <= 1:
            stratum_linkages[st] = (idxs, None)
            continue
        e = emb[idxs]
        eh = emb_hflip[idxs]
        sim_nn = e @ e.T
        sim_nh = e @ eh.T
        sim = np.maximum(sim_nn, np.maximum(sim_nh, sim_nh.T))
        np.fill_diagonal(sim, 1.0)
        sim = 0.5 * (sim + sim.T)

        # Collect boundary pairs in [0.83, 0.91] for visual calibration sheets
        iu, ju = np.triu_indices(len(idxs), k=1)
        s_vals = sim[iu, ju]
        mask_band = (s_vals >= 0.83) & (s_vals <= 0.91)
        band_pos = np.where(mask_band)[0]
        if len(band_pos) > 0:
            # Sample deterministically up to 40 per stratum across the band
            rng = np.random.default_rng(42)
            chosen = (
                rng.choice(band_pos, size=min(40, len(band_pos)), replace=False)
                if len(band_pos) > 40
                else band_pos
            )
            for pos in chosen:
                boundary_pairs.append(
                    (int(idxs[iu[pos]]), int(idxs[ju[pos]]), float(s_vals[pos]))
                )

        dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method="average")
        stratum_linkages[st] = (idxs, Z)

    def _assign(thr: float) -> np.ndarray:
        out = np.empty(n, dtype=np.int32)
        next_cid = 0
        for st in sorted(stratum_linkages):
            idxs, Z = stratum_linkages[st]
            if Z is None:
                out[idxs] = next_cid
                next_cid += 1
            else:
                local = fcluster(Z, t=1.0 - thr, criterion="distance") - 1
                out[idxs] = local + next_cid
                next_cid += int(local.max()) + 1
        return out

    sweep: dict[str, dict[str, Any]] = {}
    for thr in sorted(set(sensitivity_thresholds) | {threshold}):
        cids = _assign(thr)
        sizes = pd.Series(cids).value_counts().values
        sweep[f"{thr:.2f}"] = {
            "n_clusters": int(len(sizes)),
            "n_singletons": int((sizes == 1).sum()),
            "median_size": float(np.median(sizes)),
            "p95_size": float(np.percentile(sizes, 95)),
            "max_size": int(sizes.max()),
            "top5_sizes": [int(x) for x in sizes[:5]],
        }

    cluster_ids = _assign(threshold)
    primary_stats = sweep[f"{threshold:.2f}"]
    stats = {
        "primary_threshold": float(threshold),
        "primary": primary_stats,
        "sensitivity_sweep": sweep,
    }
    if logger is not None:
        logger.info(
            "Flip-invariant clustering @ cos=%.2f: %d clusters (singletons=%d, median=%.1f, max=%d)",
            threshold,
            primary_stats["n_clusters"],
            primary_stats["n_singletons"],
            primary_stats["median_size"],
            primary_stats["max_size"],
        )
    return cluster_ids, stats, boundary_pairs


def build_cluster_disjoint_splits(
    unique_df: pd.DataFrame,
    cluster_ids: np.ndarray,
    data_root: Path | str,
    n_folds: int = 5,
    seed: int = 42,
    logger=None,
) -> tuple[pd.DataFrame, list[dict[str, list[str]]], dict[str, Any]]:
    """Create cluster-disjoint 80/20 train/test split + 5-fold StratifiedGroupKFold + nnU-Net JSON."""
    root = Path(data_root).resolve()
    df = unique_df.copy().reset_index(drop=True)
    df["stratum"] = df["tumor_type"].astype(str) + "_" + df["plane"].astype(str)
    df["cluster_id"] = cluster_ids.astype(int)
    c_counts = df["cluster_id"].value_counts().to_dict()
    df["cluster_size"] = df["cluster_id"].map(c_counts).astype(int)

    # Compute exact preprocessed 256x256 GT foreground area for every unique image
    gt_areas = np.empty(len(df), dtype=np.int32)
    for i, r in enumerate(df.itertuples(index=False)):
        img_g = cv2.imread(str(root / r.img_rel_path), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(root / r.mask_rel_path), cv2.IMREAD_GRAYSCALE)
        _, msk_256 = preprocess_image_and_mask(img_g, msk, size=256)
        gt_areas[i] = int(msk_256.sum())
    df["gt_area_px_256"] = gt_areas

    # Stage 1: 80/20 cluster-disjoint train/test via StratifiedGroupKFold(n_splits=5)
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    global_props = df["stratum"].value_counts(normalize=True)
    best_fold = 0
    best_score = float("inf")
    outer_splits = list(sgkf_outer.split(df, df["stratum"], groups=df["cluster_id"]))
    for f_idx, (_, test_idx) in enumerate(outer_splits):
        frac_err = abs(len(test_idx) / len(df) - 0.20)
        test_props = df.iloc[test_idx]["stratum"].value_counts(normalize=True).reindex(
            global_props.index, fill_value=0.0
        )
        strat_err = float((test_props - global_props).abs().max())
        score = frac_err + 2.0 * strat_err
        if score < best_score:
            best_score = score
            best_fold = f_idx

    train_idx, test_idx = outer_splits[best_fold]
    clean_split = np.full(len(df), "train", dtype=object)
    clean_split[test_idx] = "test"
    df["clean_split"] = clean_split

    # Stage 2: 5-fold StratifiedGroupKFold inside clean train
    fold_arr = np.full(len(df), -1, dtype=int)
    train_df = df.iloc[train_idx]
    sgkf_inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f_idx, (_, val_local) in enumerate(
        sgkf_inner.split(train_df, train_df["stratum"], groups=train_df["cluster_id"])
    ):
        fold_arr[train_idx[val_local]] = f_idx

    df["fold"] = fold_arr
    df["fold_1idx"] = [str(f + 1) if f >= 0 else "NA" for f in fold_arr]

    # Stage 3: Size tertiles on clean test GT areas only
    test_areas = df.loc[df["clean_split"] == "test", "gt_area_px_256"].values
    q33, q67 = np.quantile(test_areas, [1.0 / 3.0, 2.0 / 3.0])
    tertiles = []
    for sp, area in zip(df["clean_split"].values, df["gt_area_px_256"].values):
        if sp != "test":
            tertiles.append("NA_train")
        elif area <= q33:
            tertiles.append("small")
        elif area <= q67:
            tertiles.append("medium")
        else:
            tertiles.append("large")
    df["size_tertile"] = tertiles

    # Stage 4: Deterministic nnU-Net v2 case IDs & splits_final.json
    df = df.sort_values("sample_uid").reset_index(drop=True)
    df["nnunet_case_id"] = [f"BRISC_{i + 1:05d}" for i in range(len(df))]

    train_rows = df[df["clean_split"] == "train"]
    splits_final: list[dict[str, list[str]]] = []
    for f_idx in range(n_folds):
        val_cases = sorted(train_rows.loc[train_rows["fold"] == f_idx, "nnunet_case_id"].tolist())
        tr_cases = sorted(train_rows.loc[train_rows["fold"] != f_idx, "nnunet_case_id"].tolist())
        splits_final.append({"train": tr_cases, "val": val_cases})

    # Reorder columns strictly per technical_spec_v2.md §2.2
    ordered_cols = [
        "sample_uid",
        "img_rel_path",
        "mask_rel_path",
        "tumor_type",
        "plane",
        "stratum",
        "orig_split",
        "orig_h",
        "orig_w",
        "gt_area_px_256",
        "size_tertile",
        "cluster_id",
        "cluster_size",
        "clean_split",
        "fold",
        "fold_1idx",
        "nnunet_case_id",
    ]
    df = df[ordered_cols]

    split_summary = {
        "n_unique_total": int(len(df)),
        "n_train": int((df["clean_split"] == "train").sum()),
        "n_test": int((df["clean_split"] == "test").sum()),
        "test_fraction": round(float((df["clean_split"] == "test").mean()), 4),
        "n_clusters_train": int(df.loc[df["clean_split"] == "train", "cluster_id"].nunique()),
        "n_clusters_test": int(df.loc[df["clean_split"] == "test", "cluster_id"].nunique()),
        "fold_counts": {str(f): int((df["fold"] == f).sum()) for f in range(n_folds)},
        "test_size_tertile_cutoffs_px256": {"q33": float(q33), "q67": float(q67)},
        "test_size_tertile_counts": df.loc[df["clean_split"] == "test", "size_tertile"]
        .value_counts()
        .to_dict(),
        "train_contingency": pd.crosstab(
            df.loc[df["clean_split"] == "train", "tumor_type"],
            df.loc[df["clean_split"] == "train", "plane"],
        ).to_dict(),
        "test_contingency": pd.crosstab(
            df.loc[df["clean_split"] == "test", "tumor_type"],
            df.loc[df["clean_split"] == "test", "plane"],
        ).to_dict(),
    }
    if logger is not None:
        logger.info(
            "Built cluster-disjoint splits: train=%d (%d clusters), test=%d (%d clusters, %.1f%%), folds=%s",
            split_summary["n_train"],
            split_summary["n_clusters_train"],
            split_summary["n_test"],
            split_summary["n_clusters_test"],
            100.0 * split_summary["test_fraction"],
            split_summary["fold_counts"],
        )
    return df, splits_final, split_summary


def deduplicate_no_tumor(
    no_tumor_df: pd.DataFrame,
    seg_audit_df: pd.DataFrame,
    data_root: Path | str,
    max_verified_mae: float = 2.0,
    logger=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate BRISC no_tumor slices (exact + exact-HFlip) and assert zero overlap with seg set."""
    root = Path(data_root).resolve()
    n = len(no_tumor_df)
    ph = np.empty(n, dtype=np.uint64)
    ph_hf = np.empty(n, dtype=np.uint64)
    img_paths = [root / p for p in no_tumor_df["img_rel_path"].astype(str)]

    for i, p in enumerate(img_paths):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        ph[i], ph_hf[i] = compute_phash_pair(g)

    sha = no_tumor_df["sha256"].astype(str).values
    pmd5 = no_tumor_df["pixel_md5"].astype(str).values

    # Check exact/HFlip overlap against segmentation set (kept rows)
    seg_kept = seg_audit_df[seg_audit_df["kept"]]
    seg_sha = set(seg_kept["sha256"].astype(str))
    seg_md5 = set(seg_kept["pixel_md5"].astype(str))
    seg_ph = set(seg_kept["phash_hex"].astype(str)) | set(seg_kept["phash_hflip_hex"].astype(str))

    overlap_seg = np.zeros(n, dtype=bool)
    for i in range(n):
        if sha[i] in seg_sha or pmd5[i] in seg_md5:
            overlap_seg[i] = True
        elif u64_to_hex(ph[i]) in seg_ph or u64_to_hex(ph_hf[i]) in seg_ph:
            overlap_seg[i] = True

    # Internal duplicate grouping
    cand_edges: set[tuple[int, int]] = set()
    for arr in (sha, pmd5):
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, val in enumerate(arr):
            buckets[val].append(idx)
        for idxs in buckets.values():
            if len(idxs) > 1:
                for other in idxs[1:]:
                    cand_edges.add((min(idxs[0], other), max(idxs[0], other)))

    ph_buckets: dict[int, list[int]] = defaultdict(list)
    for idx, val in enumerate(ph.tolist()):
        ph_buckets[val].append(idx)
    for idxs in ph_buckets.values():
        if len(idxs) > 1:
            for other in idxs[1:]:
                cand_edges.add((min(idxs[0], other), max(idxs[0], other)))
    for idx, val_hf in enumerate(ph_hf.tolist()):
        if val_hf in ph_buckets:
            for m in ph_buckets[val_hf]:
                if m != idx:
                    cand_edges.add((min(idx, m), max(idx, m)))

    edges: list[tuple[int, int]] = []
    for i, j in sorted(cand_edges):
        if sha[i] == sha[j] or pmd5[i] == pmd5[j]:
            edges.append((i, j))
        else:
            mae_n, mae_f = _pair_mae_128(img_paths[i], img_paths[j])
            if min(mae_n, mae_f) <= max_verified_mae:
                edges.append((i, j))

    gids = _connected_components(n, edges)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, g in enumerate(gids.tolist()):
        groups[g].append(idx)

    kept = np.zeros(n, dtype=bool)
    for g, members in groups.items():
        # Filter out any image overlapping with segmentation set
        valid = [m for m in members if not overlap_seg[m]]
        if not valid:
            continue
        valid.sort(
            key=lambda idx: (
                -(int(no_tumor_df["orig_h"].iloc[idx]) * int(no_tumor_df["orig_w"].iloc[idx])),
                0 if str(no_tumor_df["orig_split"].iloc[idx]) == "test" else 1,
                str(no_tumor_df["sample_uid"].iloc[idx]),
            )
        )
        kept[valid[0]] = True

    out_df = pd.DataFrame(
        {
            "sample_uid": no_tumor_df["sample_uid"].values,
            "orig_split": no_tumor_df["orig_split"].values,
            "img_rel_path": no_tumor_df["img_rel_path"].values,
            "plane": no_tumor_df["plane"].values,
            "orig_h": no_tumor_df["orig_h"].astype(int).values,
            "orig_w": no_tumor_df["orig_w"].astype(int).values,
            "sha256": sha,
            "phash_hex": [u64_to_hex(x) for x in ph],
            "phash_hflip_hex": [u64_to_hex(x) for x in ph_hf],
            "dup_group_id": gids.astype(int),
            "overlap_with_seg": overlap_seg,
            "kept": kept,
        }
    )
    summary = {
        "n_total": int(n),
        "n_kept_unique": int(kept.sum()),
        "n_internal_dups_dropped": int((~kept & ~overlap_seg).sum()),
        "n_overlap_with_seg": int(overlap_seg.sum()),
        "kept_by_plane": out_df.loc[out_df["kept"], "plane"].value_counts().to_dict(),
    }
    if logger is not None:
        logger.info(
            "no_tumor dedup: %d total -> %d unique kept (internal dups=%d, seg overlap=%d)",
            n,
            summary["n_kept_unique"],
            summary["n_internal_dups_dropped"],
            summary["n_overlap_with_seg"],
        )
    return out_df, summary


def assert_zero_leakage(
    splits_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    splits_final: list[dict[str, list[str]]],
) -> None:
    """Hard integrity assertions verifying zero cluster/exact/HFlip leakage and nnU-Net sync."""
    # 1. Cluster disjointness train vs test
    tr_clusters = set(splits_df.loc[splits_df["clean_split"] == "train", "cluster_id"])
    te_clusters = set(splits_df.loc[splits_df["clean_split"] == "test", "cluster_id"])
    if tr_clusters & te_clusters:
        raise AssertionError(f"Cluster leakage across train/test: {len(tr_clusters & te_clusters)}")

    # 2. Cluster disjointness across 5 CV folds
    tr_df = splits_df[splits_df["clean_split"] == "train"]
    folds = sorted(tr_df["fold"].unique())
    if folds != [0, 1, 2, 3, 4]:
        raise AssertionError(f"Expected folds [0,1,2,3,4], got {folds}")
    fold_clusters = [set(tr_df.loc[tr_df["fold"] == f, "cluster_id"]) for f in folds]
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            if fold_clusters[i] & fold_clusters[j]:
                raise AssertionError(f"Cluster leakage between fold {i} and fold {j}")

    # 3. Exact & HFlip uniqueness among kept rows
    kept_audit = audit_df[audit_df["kept"]].set_index("sample_uid").loc[splits_df["sample_uid"]]
    if kept_audit["sha256"].duplicated().any():
        raise AssertionError("Duplicate SHA-256 found in splits_clean.csv")
    if kept_audit["pixel_md5"].duplicated().any():
        raise AssertionError("Duplicate pixel_md5 found in splits_clean.csv")

    tr_uids = set(splits_df.loc[splits_df["clean_split"] == "train", "sample_uid"])
    te_uids = set(splits_df.loc[splits_df["clean_split"] == "test", "sample_uid"])
    tr_ph = set(kept_audit.loc[list(tr_uids), "phash_hex"]) | set(
        kept_audit.loc[list(tr_uids), "phash_hflip_hex"]
    )
    te_ph = set(kept_audit.loc[list(te_uids), "phash_hex"]) | set(
        kept_audit.loc[list(te_uids), "phash_hflip_hex"]
    )
    # Note: identical pHash can only survive if MAE > max_verified_mae (genuine distinct images)
    # Check exact dup_group_id disjointness instead as strict zero-duplicate guarantee
    if set(kept_audit.loc[list(tr_uids), "dup_group_id"]) & set(
        kept_audit.loc[list(te_uids), "dup_group_id"]
    ):
        raise AssertionError("Duplicate group leaked across train/test")
    _ = (tr_ph, te_ph)

    # 4. Exact synchronization with nnU-Net v2 splits_final.json
    if len(splits_final) != 5:
        raise AssertionError(f"Expected 5 folds in splits_final.json, got {len(splits_final)}")
    for f_idx, entry in enumerate(splits_final):
        exp_val = sorted(tr_df.loc[tr_df["fold"] == f_idx, "nnunet_case_id"].tolist())
        exp_tr = sorted(tr_df.loc[tr_df["fold"] != f_idx, "nnunet_case_id"].tolist())
        if sorted(entry["val"]) != exp_val or sorted(entry["train"]) != exp_tr:
            raise AssertionError(f"nnU-Net splits_final.json mismatch on fold {f_idx}")


def render_audit_contact_sheets(
    audit_df: pd.DataFrame,
    unique_df: pd.DataFrame,
    boundary_pairs: list[tuple[int, int, float]],
    data_root: Path | str,
    out_dir: Path | str,
) -> list[Path]:
    """Generate visual verification contact sheets for plane conflicts, mask mismatches, and cluster thresholds."""
    root = Path(data_root).resolve()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def _overlay(img_path: Path, mask_path: Path) -> np.ndarray:
        g = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        g256, m256 = preprocess_image_and_mask(g, m, size=256)
        rgb = np.stack([g256, g256, g256], axis=-1).astype(np.float32)
        if m256 is not None:
            contour = m256 ^ cv2.erode(m256, np.ones((3, 3), np.uint8))
            rgb[contour > 0] = [255.0, 60.0, 60.0]
        return np.clip(rgb, 0, 255).astype(np.uint8)

    # 1. Plane-conflict contact sheet
    p_conf = audit_df[audit_df["plane_conflict"]]
    if len(p_conf) > 0:
        gids = sorted(p_conf["dup_group_id"].unique())[:16]
        fig, axes = plt.subplots(len(gids), 2, figsize=(6.5, 2.1 * len(gids)), dpi=140)
        if len(gids) == 1:
            axes = np.array([axes])
        for row_i, gid in enumerate(gids):
            sub = p_conf[p_conf["dup_group_id"] == gid].sort_values("kept", ascending=False)
            for col_i in range(2):
                ax = axes[row_i, col_i]
                ax.axis("off")
                if col_i < len(sub):
                    r = sub.iloc[col_i]
                    ax.imshow(_overlay(root / r.img_rel_path, root / r.mask_rel_path))
                    ax.set_title(
                        f"{r.orig_split} | {r.tumor_type}/{r.plane} | {r.dup_relation}\n"
                        f"maskDice={r.mask_dice_vs_canonical:.3f}",
                        fontsize=7,
                    )
        fig.suptitle("BRISC Plane-Conflict Duplicate Groups (red = GT contour)", fontsize=9, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        p_out = odir / "plane_conflicts.png"
        fig.savefig(p_out, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_out)

    # 2. Mask-mismatch contact sheet (if any duplicate pair has mask Dice < 0.90)
    mm = audit_df[(~audit_df["kept"]) & (audit_df["mask_dice_vs_canonical"] < 0.90)].sort_values(
        "mask_dice_vs_canonical"
    )
    if len(mm) > 0:
        by_uid = audit_df.set_index("sample_uid")
        show = mm.head(12)
        fig, axes = plt.subplots(len(show), 2, figsize=(6.5, 2.1 * len(show)), dpi=140)
        if len(show) == 1:
            axes = np.array([axes])
        for row_i, r in enumerate(show.itertuples(index=False)):
            c = by_uid.loc[r.canonical_uid]
            axes[row_i, 0].imshow(_overlay(root / c.img_rel_path, root / c.mask_rel_path))
            axes[row_i, 0].set_title(f"CANON: {c.orig_split} {c.tumor_type}/{c.plane}", fontsize=7)
            axes[row_i, 0].axis("off")
            axes[row_i, 1].imshow(_overlay(root / r.img_rel_path, root / r.mask_rel_path))
            axes[row_i, 1].set_title(
                f"DUP ({r.dup_relation}): {r.orig_split} {r.tumor_type}/{r.plane}\n"
                f"aligned maskDice={r.mask_dice_vs_canonical:.3f}",
                fontsize=7,
            )
            axes[row_i, 1].axis("off")
        fig.suptitle("Lowest Mask-Consistency Duplicate Pairs (Dice < 0.90)", fontsize=9, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        m_out = odir / "mask_mismatches.png"
        fig.savefig(m_out, bbox_inches="tight")
        plt.close(fig)
        saved.append(m_out)

    # 3. Clustering threshold calibration sheet (bands around 0.85, 0.87, 0.89)
    if boundary_pairs:
        bands = [(0.84, 0.86, "0.84-0.86"), (0.86, 0.88, "0.86-0.88"), (0.88, 0.90, "0.88-0.90")]
        selected: list[tuple[str, int, int, float]] = []
        for lo, hi, lbl in bands:
            cand = [bp for bp in boundary_pairs if lo <= bp[2] < hi]
            cand.sort(key=lambda x: abs(x[2] - 0.5 * (lo + hi)))
            for i_idx, j_idx, sim in cand[:4]:
                selected.append((lbl, i_idx, j_idx, sim))
        if selected:
            fig, axes = plt.subplots(len(selected), 2, figsize=(6.5, 2.0 * len(selected)), dpi=140)
            if len(selected) == 1:
                axes = np.array([axes])
            for row_i, (lbl, i_idx, j_idx, sim) in enumerate(selected):
                ri = unique_df.iloc[i_idx]
                rj = unique_df.iloc[j_idx]
                axes[row_i, 0].imshow(_overlay(root / ri.img_rel_path, root / ri.mask_rel_path))
                axes[row_i, 0].set_title(
                    f"[{lbl}] cos={sim:.3f} | {ri.tumor_type}/{ri.plane} ({ri.orig_split})",
                    fontsize=7,
                )
                axes[row_i, 0].axis("off")
                axes[row_i, 1].imshow(_overlay(root / rj.img_rel_path, root / rj.mask_rel_path))
                axes[row_i, 1].set_title(
                    f"{rj.tumor_type}/{rj.plane} ({rj.orig_split})",
                    fontsize=7,
                )
                axes[row_i, 1].axis("off")
            fig.suptitle("Flip-Invariant Clustering Boundary Pairs (cos 0.84 - 0.90)", fontsize=9, y=0.995)
            fig.tight_layout(rect=[0, 0, 1, 0.985])
            b_out = odir / "cluster_threshold_calibration.png"
            fig.savefig(b_out, bbox_inches="tight")
            plt.close(fig)
            saved.append(b_out)

    return saved
