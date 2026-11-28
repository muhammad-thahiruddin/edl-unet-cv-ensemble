"""Pilot: does FUSING U_EDL and U_Ens beat each signal alone?  (Isu 2 / R4)

Exploratory, inference-cache-only analysis -- no retraining, no GPU.
Uses `outputs_new/paper_artifacts/inference_cache/test_inference_*.npz`
(860 BRISC test images, 256x256; fields preds, mean_prob, u_edl, u_ens, targets).

Signals compared (all from the SAME full_edl CV ensemble):
  U_EDL     mean vacuity across folds                      (paper Eq. 7)
  U_Ens     inter-fold variance of p(tumor)                (paper Eq. 8)
  H         predictive entropy of the ensemble mean p_bar  (= "total" uncertainty;
            for K=2 it has the same ranking as 1 - confidence)
  MI~       mutual information, 2nd-order Taylor approx  Var / (2 p_bar (1 - p_bar))
            (per-member probabilities are not cached, so exact MI is unavailable)
Fusions:
  F_rank    rank-average of U_EDL and U_Ens               (no fitting)
  F_rank3   rank-average of U_EDL, U_Ens and H             (no fitting)
  F_learn   logistic regression on [log U_EDL, log U_Ens, H], cross-fitted
            over 5 image-level folds (a pixel is only ever scored by a model
            that never saw its image)
  F_ridge   (image level only) ridge regression of 1 - Dice on image-level
            means of the signals, cross-fitted over the same image folds

Tasks:
  A. pixel-level error detection (error = pred != GT): AUROC, AUPRC in three
     regions (all pixels; tumor region GT u pred; GT boundary band +/-5 px)
  B. image-level failure prediction / selective prediction (risk = 1 - per-image
     Dice): Spearman rho, partial rho controlling for predicted tumor area,
     AURC, E-AURC (= AURC - oracle), retained per-image Dice at 90/80/50 %
     coverage, AUROC for detecting Dice < 0.8 and Dice < 0.5.
  C. agreement between U_EDL and U_Ens (the "orthogonal" claim, R4).

95 % CIs: image-level bootstrap (pixels inside an image are not independent).
Pixel metrics use per-image histograms over 1024 global quantile bins so the
bootstrap is a matrix product (AUROC/AUPRC exact up to that binning).

DECISION RULE (fixed before looking at results):
  Fusion is "worth developing" only if, versus the BEST single signal of the
  same ensemble (U_EDL, U_Ens or H), it improves BOTH primary endpoints
    P1: pixel-level AUROC, all pixels
    P2: image-level AURC (whole-image mean score, risk = 1 - Dice)
  with the 95 % bootstrap CI of the paired difference excluding 0, and by a
  practically relevant margin (>= 0.01 AUROC; >= 5 % relative AURC reduction).

Caveats: test set used for an exploratory comparison (fixed-rule fusions need
no fitting; learned fusions are cross-fitted); folds still slice-level (Isu 1),
so numbers will change after the folds are rebuilt -- the RELATIVE ranking of
signals is what this pilot is for.

Memory: designed for a ~4 GB RAM laptop -- arrays are extracted once to .npy
and then memory-mapped and processed in chunks of images.

Usage:
    python scripts/revision/fusion_pilot.py
    python scripts/revision/fusion_pilot.py --n-boot 200   # quick run
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs_new" / "paper_artifacts" / "inference_cache"
OUT = ROOT / "outputs_new" / "revision" / "fusion_pilot"

EPS = 1e-6
N_QBINS = 1024          # histogram bins for pixel-level bootstrap
N_RANK = 65536          # resolution of the quantile transform used for rank fusion
SAMPLE_PER_IMG = 2000   # pixels per image used for quantile edges + logistic fit
BAND_PX = 5
N_FOLDS = 5
CHUNK = 20


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------
# data access (extract once -> memory-map)
# ----------------------------------------------------------------------------
def extract_npz(variant: str) -> dict:
    """Extract each array of the cached .npz into its own .npy (one array in RAM
    at a time), then return memory-mapped views."""
    src = CACHE / f"test_inference_{variant}.npz"
    dst = OUT / "_npy" / variant
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        names = [n[:-4] for n in zf.namelist() if n.endswith(".npy")]
    for k in names:
        f = dst / f"{k}.npy"
        if not f.exists():
            log(f"  extracting {variant}/{k} ...")
            with np.load(src) as z:
                arr = z[k]
                if k == "mean_prob":           # keep only p(tumor)
                    arr = arr[:, 1]
                np.save(f, arr)
                del arr
    return {k: np.load(dst / f"{k}.npy", mmap_mode="r") for k in names}


# ----------------------------------------------------------------------------
# per-pixel signals
# ----------------------------------------------------------------------------
def pixel_signals(d: dict, sl: slice, has_edl: bool) -> dict:
    p = np.clip(np.asarray(d["mean_prob"][sl], dtype=np.float32), EPS, 1 - EPS)
    var = np.asarray(d["u_ens"][sl], dtype=np.float32)
    H = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    mi = np.minimum(var / (2 * p * (1 - p)), H)
    s = {"U_Ens": var, "H": H, "MI~": mi}
    if has_edl:
        s["U_EDL"] = np.asarray(d["u_edl"][sl], dtype=np.float32)
    return s


def learn_features(s: dict) -> np.ndarray:
    return np.stack([np.log(s["U_EDL"] + 1e-9), np.log(s["U_Ens"] + 1e-12), s["H"]], axis=-1)


def regions(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Boolean masks (n, H, W): all, tumor (GT u pred), GT boundary band."""
    k = np.ones((2 * BAND_PX + 1,) * 2, np.uint8)
    band = np.zeros_like(gt, dtype=bool)
    for i in range(gt.shape[0]):
        m = gt[i].astype(np.uint8)
        if m.any():
            band[i] = (cv2.dilate(m, k) > 0) & (cv2.erode(m, k) == 0)
    return {"all": np.ones_like(gt, dtype=bool), "tumor": (pred > 0) | (gt > 0), "band": band}


def dilated_pred(pred: np.ndarray) -> np.ndarray:
    k = np.ones((2 * BAND_PX + 1,) * 2, np.uint8)
    out = np.zeros_like(pred, dtype=bool)
    for i in range(pred.shape[0]):
        m = pred[i].astype(np.uint8)
        out[i] = cv2.dilate(m, k) > 0 if m.any() else True
    return out


# ----------------------------------------------------------------------------
# metric helpers
# ----------------------------------------------------------------------------
def auc_from_hist(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUROC from histograms over ascending score bins; works on (..., nb)."""
    P, N = pos.sum(-1), neg.sum(-1)
    below = np.cumsum(neg, -1) - neg
    return (pos * (below + 0.5 * neg)).sum(-1) / (P * N)


def ap_from_hist(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    pos_d, neg_d = pos[..., ::-1], neg[..., ::-1]
    tp, fp = np.cumsum(pos_d, -1), np.cumsum(neg_d, -1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0.0)
    return (pos_d * prec).sum(-1) / pos.sum(-1)


def aurc(score: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    r = np.cumsum(risk[order]) / np.arange(1, len(risk) + 1)
    return float(r.mean())


def retained_dice(score, dice, cov):
    k = int(round(cov * len(score)))
    return float(dice[np.argsort(score, kind="stable")[:k]].mean())


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def fail_auroc(score, dice, thr):
    from sklearn.metrics import roc_auc_score
    y = (dice < thr).astype(int)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def image_metrics(score, dice, area):
    risk = 1 - dice
    orc = aurc(risk, risk)
    a = aurc(score, risk)
    return {
        "spearman_rho": float(stats.spearmanr(score, risk)[0]),
        "partial_rho_area": partial_spearman(score, risk, area),
        "AURC": a,
        "E_AURC": a - orc,
        "AURC_oracle": orc,
        "AURC_random": float(risk.mean()),
        "dice@90": retained_dice(score, dice, 0.9),
        "dice@80": retained_dice(score, dice, 0.8),
        "dice@50": retained_dice(score, dice, 0.5),
        "AUROC_fail<0.8": fail_auroc(score, dice, 0.8),
        "AUROC_fail<0.5": fail_auroc(score, dice, 0.5),
    }


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ----------------------------------------------------------------------------
# main analysis for one variant
# ----------------------------------------------------------------------------
def analyse(variant: str, has_edl: bool, n_boot: int, seed: int) -> dict:
    log(f"=== {variant} ===")
    d = extract_npz(variant)
    n = d["preds"].shape[0]
    rng = np.random.default_rng(seed)
    img_fold = rng.permutation(np.arange(n) % N_FOLDS)
    chunks = [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
    base = ["U_EDL", "U_Ens", "H", "MI~"] if has_edl else ["U_Ens", "H", "MI~"]

    # ---------------- pass 1: per-image stats + pixel sample -----------------
    log("pass 1: image-level aggregates + pixel sample")
    dice = np.zeros(n); err_rate = np.zeros(n); area = np.zeros(n)
    tp_all = np.zeros(n); fp_all = np.zeros(n); fn_all = np.zeros(n)
    img = {f"{s}|{agg}": np.zeros(n) for s in base for agg in ("whole", "predreg")}
    samp = {s: [] for s in base}; samp_err = []; samp_img = []
    for sl in chunks:
        pred = np.asarray(d["preds"][sl]); gt = np.asarray(d["targets"][sl])
        s = pixel_signals(d, sl, has_edl)
        pr = dilated_pred(pred)
        err = pred != gt
        idx = np.arange(sl.start, sl.stop)
        tp = ((pred == 1) & (gt == 1)).sum((1, 2)); fp = ((pred == 1) & (gt == 0)).sum((1, 2))
        fn = ((pred == 0) & (gt == 1)).sum((1, 2))
        tp_all[idx], fp_all[idx], fn_all[idx] = tp, fp, fn
        dice[idx] = 2 * tp / (2 * tp + fp + fn + 1e-8)
        err_rate[idx] = err.mean((1, 2)); area[idx] = pred.sum((1, 2))
        for k in base:
            img[f"{k}|whole"][idx] = s[k].mean((1, 2))
            img[f"{k}|predreg"][idx] = (s[k] * pr).sum((1, 2)) / pr.sum((1, 2))
        flat = pred.shape[1] * pred.shape[2]
        pick = rng.integers(0, flat, size=(len(idx), SAMPLE_PER_IMG))
        for k in base:
            samp[k].append(np.take_along_axis(s[k].reshape(len(idx), -1), pick, 1).ravel())
        samp_err.append(np.take_along_axis(err.reshape(len(idx), -1), pick, 1).ravel())
        samp_img.append(np.repeat(idx, SAMPLE_PER_IMG))
    samp = {k: np.concatenate(v) for k, v in samp.items()}
    samp_err = np.concatenate(samp_err); samp_img = np.concatenate(samp_img)

    # quantile edges (fine ones for rank fusion, coarse ones for histograms)
    qf = np.linspace(0, 1, N_RANK + 1)[1:-1]
    qc = np.linspace(0, 1, N_QBINS + 1)[1:-1]
    fine = {k: np.quantile(samp[k], qf) for k in base}

    def qrank(k, x):
        return np.searchsorted(fine[k], x, side="right").astype(np.float32) / (N_RANK - 1)

    fusions = []
    if has_edl:
        fusions = ["F_rank", "F_rank3", "F_learn"]
        samp["F_rank"] = (qrank("U_EDL", samp["U_EDL"]) + qrank("U_Ens", samp["U_Ens"])) / 2
        samp["F_rank3"] = (qrank("U_EDL", samp["U_EDL"]) + qrank("U_Ens", samp["U_Ens"])
                           + qrank("H", samp["H"])) / 3
        # cross-fitted logistic fusion
        Xs = learn_features({k: samp[k] for k in ("U_EDL", "U_Ens", "H")})
        models = []
        samp["F_learn"] = np.zeros(len(samp_err), np.float32)
        coefs = []
        for f in range(N_FOLDS):
            tr = img_fold[samp_img] != f
            sc = StandardScaler().fit(Xs[tr])
            lr = LogisticRegression(max_iter=500).fit(sc.transform(Xs[tr]), samp_err[tr])
            models.append((sc, lr)); coefs.append(lr.coef_.ravel().tolist())
            te = ~tr
            samp["F_learn"][te] = lr.decision_function(sc.transform(Xs[te]))
    scores = base + fusions
    coarse = {k: np.quantile(samp[k], qc) for k in scores}
    corr_pix = (float(stats.spearmanr(samp["U_EDL"], samp["U_Ens"])[0]) if has_edl else None)

    # ---------------- pass 2: per-image histograms ---------------------------
    log("pass 2: per-image pixel histograms")
    regs = ["all", "tumor", "band"]
    hist = np.zeros((len(scores), len(regs), 2, n, N_QBINS), np.int32)
    if has_edl:
        for k in ("F_rank", "F_rank3", "F_learn"):
            for agg in ("whole", "predreg"):
                img[f"{k}|{agg}"] = np.zeros(n)
    for sl in chunks:
        pred = np.asarray(d["preds"][sl]); gt = np.asarray(d["targets"][sl])
        s = pixel_signals(d, sl, has_edl)
        idx = np.arange(sl.start, sl.stop)
        if has_edl:
            s["F_rank"] = (qrank("U_EDL", s["U_EDL"]) + qrank("U_Ens", s["U_Ens"])) / 2
            s["F_rank3"] = (qrank("U_EDL", s["U_EDL"]) + qrank("U_Ens", s["U_Ens"])
                            + qrank("H", s["H"])) / 3
            X = learn_features(s)
            fl = np.zeros(pred.shape, np.float32)
            for j, i in enumerate(idx):
                sc, lr = models[img_fold[i]]
                fl[j] = lr.decision_function(sc.transform(X[j].reshape(-1, 3))).reshape(pred.shape[1:])
            s["F_learn"] = fl
            pr = dilated_pred(pred)
            for k in ("F_rank", "F_rank3"):
                img[f"{k}|whole"][idx] = s[k].mean((1, 2))
                img[f"{k}|predreg"][idx] = (s[k] * pr).sum((1, 2)) / pr.sum((1, 2))
            prob = 1 / (1 + np.exp(-fl))
            img["F_learn|whole"][idx] = prob.mean((1, 2))
            img["F_learn|predreg"][idx] = (prob * pr).sum((1, 2)) / pr.sum((1, 2))
        err = pred != gt
        R = regions(pred, gt)
        local = np.repeat(np.arange(len(idx)), pred.shape[1] * pred.shape[2]).reshape(pred.shape)
        for si, k in enumerate(scores):
            b = np.searchsorted(coarse[k], s[k], side="right")
            key = local * N_QBINS + b
            for ri, r in enumerate(regs):
                for ci_, cls in enumerate((err, ~err)):
                    m = R[r] & cls
                    h = np.bincount(key[m], minlength=len(idx) * N_QBINS)
                    hist[si, ri, ci_, idx] = h.reshape(len(idx), N_QBINS)
        del s

    # ---------------- image-level learned fusion (ridge) ---------------------
    if has_edl:
        feats = np.c_[[np.log(img[f"{k}|{a}"] + 1e-12) if k != "H" else img[f"{k}|{a}"]
                       for k in ("U_EDL", "U_Ens", "H") for a in ("whole", "predreg")]].T
        ridge = np.zeros(n)
        for f in range(N_FOLDS):
            tr = img_fold != f
            sc = StandardScaler().fit(feats[tr])
            rg = Ridge(alpha=1.0).fit(sc.transform(feats[tr]), 1 - dice[tr])
            ridge[~tr] = rg.predict(sc.transform(feats[~tr]))
        img["F_ridge|img"] = ridge
        for a in ("whole", "predreg"):   # rank-average of image-level means
            img[f"F_rankimg|{a}"] = (stats.rankdata(img[f"U_EDL|{a}"])
                                     + stats.rankdata(img[f"U_Ens|{a}"])) / 2

    # ---------------- point estimates ----------------------------------------
    log("metrics + bootstrap")
    res = {"variant": variant, "n_images": int(n),
           "pooled_dice": float(2 * tp_all.sum() / (2 * tp_all.sum() + fp_all.sum() + fn_all.sum())),
           "per_image_dice_mean": float(dice.mean()),
           "pixel": {}, "image": {}, "sanity": {}, "agreement": {}}
    for si, k in enumerate(scores):
        for ri, r in enumerate(regs):
            pos, neg = hist[si, ri, 0].sum(0).astype(float), hist[si, ri, 1].sum(0).astype(float)
            res["pixel"][f"{k}|{r}"] = {"AUROC": float(auc_from_hist(pos, neg)),
                                       "AUPRC": float(ap_from_hist(pos, neg)),
                                       "error_rate": float(pos.sum() / (pos.sum() + neg.sum()))}
    for key, sc_ in img.items():
        res["image"][key] = image_metrics(sc_, dice, area)

    # sanity checks against paper Table 4/5 numbers
    if has_edl:
        res["sanity"]["rho_img_UEDL_vs_errrate (paper 0.6548)"] = float(stats.spearmanr(img["U_EDL|whole"], err_rate)[0])
        res["sanity"]["rho_img_UEns_vs_errrate (paper 0.7797)"] = float(stats.spearmanr(img["U_Ens|whole"], err_rate)[0])
        keep = img["U_EDL|whole"] <= np.percentile(img["U_EDL|whole"], 90)
        res["sanity"]["pooled_dice_keep90_UEDL (paper 0.9335)"] = float(
            2 * tp_all[keep].sum() / (2 * tp_all[keep].sum() + fp_all[keep].sum() + fn_all[keep].sum()))
        res["agreement"] = {
            "spearman_pixel_UEDL_UEns (sample)": corr_pix,
            "spearman_image_UEDL_UEns (whole)": float(stats.spearmanr(img["U_EDL|whole"], img["U_Ens|whole"])[0]),
            "spearman_image_UEDL_UEns (predreg)": float(stats.spearmanr(img["U_EDL|predreg"], img["U_Ens|predreg"])[0]),
            "logistic_coefs_per_fold [logUEDL, logUEns, H]": coefs,
        }

    # ---------------- bootstrap ----------------------------------------------
    brng = np.random.default_rng(seed + 1)
    W = brng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)   # (B, n)
    boot_pix = {}
    for si, k in enumerate(scores):
        for ri, r in enumerate(regs):
            pos = W @ hist[si, ri, 0].astype(np.float64)
            neg = W @ hist[si, ri, 1].astype(np.float64)
            boot_pix[f"{k}|{r}"] = {"AUROC": auc_from_hist(pos, neg), "AUPRC": ap_from_hist(pos, neg)}
            for m in ("AUROC", "AUPRC"):
                res["pixel"][f"{k}|{r}"][f"{m}_CI"] = ci(boot_pix[f"{k}|{r}"][m])
    idxs = [np.repeat(np.arange(n), w.astype(int)) for w in W]
    boot_img = {}
    for key, sc_ in img.items():
        a = np.array([aurc(sc_[ix], 1 - dice[ix]) for ix in idxs])
        r_ = np.array([stats.spearmanr(sc_[ix], 1 - dice[ix])[0] for ix in idxs])
        boot_img[key] = {"AURC": a, "spearman_rho": r_}
        res["image"][key]["AURC_CI"] = ci(a)
        res["image"][key]["spearman_rho_CI"] = ci(r_)

    # ---------------- decision rule: fusion vs best single -------------------
    if has_edl:
        singles = ["U_EDL", "U_Ens", "H"]
        dec = {}
        best_p1 = max(singles, key=lambda k: res["pixel"][f"{k}|all"]["AUROC"])
        best_p2 = min(singles, key=lambda k: res["image"][f"{k}|whole"]["AURC"])
        for fz in ("F_rank", "F_rank3", "F_learn"):
            d1 = boot_pix[f"{fz}|all"]["AUROC"] - boot_pix[f"{best_p1}|all"]["AUROC"]
            p1 = res["pixel"][f"{fz}|all"]["AUROC"] - res["pixel"][f"{best_p1}|all"]["AUROC"]
            fz_img = f"{fz}|whole"
            d2 = boot_img[fz_img]["AURC"] - boot_img[f"{best_p2}|whole"]["AURC"]
            p2 = res["image"][fz_img]["AURC"] - res["image"][f"{best_p2}|whole"]["AURC"]
            rel = -p2 / res["image"][f"{best_p2}|whole"]["AURC"]
            ok1 = ci(d1)[0] > 0 and p1 >= 0.01
            ok2 = ci(d2)[1] < 0 and rel >= 0.05
            dec[fz] = {"P1_best_single": best_p1, "P1_diff_AUROC": float(p1), "P1_diff_CI": ci(d1),
                       "P2_best_single": best_p2, "P2_diff_AURC": float(p2), "P2_diff_CI": ci(d2),
                       "P2_rel_reduction": float(rel), "P1_pass": bool(ok1), "P2_pass": bool(ok2),
                       "worth_developing": bool(ok1 and ok2)}
        for fz in ("F_rankimg|whole", "F_ridge|img"):   # image-level-only fusions (P2 only)
            d2 = boot_img[fz]["AURC"] - boot_img[f"{best_p2}|whole"]["AURC"]
            p2 = res["image"][fz]["AURC"] - res["image"][f"{best_p2}|whole"]["AURC"]
            rel = -p2 / res["image"][f"{best_p2}|whole"]["AURC"]
            dec[fz] = {"P2_best_single": best_p2, "P2_diff_AURC": float(p2), "P2_diff_CI": ci(d2),
                       "P2_rel_reduction": float(rel), "P2_pass": bool(ci(d2)[1] < 0 and rel >= 0.05)}
        res["decision"] = dec
    del hist
    return res


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def fmt_ci(v, c, nd=3):
    return f"{v:.{nd}f} [{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def write_report(all_res: list, path: Path) -> None:
    L = ["# Fusion pilot -- results", "",
         "Generated by `scripts/revision/fusion_pilot.py` (exploratory; test set; "
         "current slice-level folds). 95 % CI = image-level bootstrap.", ""]
    for r in all_res:
        L += [f"## {r['variant']}", "",
              f"Pooled Dice {r['pooled_dice']:.4f} · per-image Dice {r['per_image_dice_mean']:.4f} · n = {r['n_images']}", ""]
        if r["sanity"]:
            L += ["**Sanity checks vs paper:** " + "; ".join(f"{k} = {v:.4f}" for k, v in r["sanity"].items()), ""]
        L += ["### A. Pixel-level error detection", "",
              "| Signal | AUROC all | AUPRC all | AUROC tumor | AUPRC tumor | AUROC band | AUPRC band |",
              "|---|---|---|---|---|---|---|"]
        sigs = sorted({k.split("|")[0] for k in r["pixel"]}, key=lambda s: list(r["pixel"]).index(f"{s}|all"))
        for s in sigs:
            row = [s]
            for reg in ("all", "tumor", "band"):
                m = r["pixel"][f"{s}|{reg}"]
                row += [fmt_ci(m["AUROC"], m["AUROC_CI"]), fmt_ci(m["AUPRC"], m["AUPRC_CI"])]
            L.append("| " + " | ".join(row) + " |")
        er = r["pixel"][f"{sigs[0]}|all"]["error_rate"]
        L += ["", f"Pixel error rate (all pixels) = {er:.4f} (= AUPRC of a random score).", "",
              "### B. Image-level (risk = 1 − per-image Dice)", "",
              "| Score | ρ | partial ρ (area) | AURC ↓ | E-AURC ↓ | Dice@90% | Dice@80% | Dice@50% | AUROC Dice<0.8 | AUROC Dice<0.5 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, m in r["image"].items():
            L.append(f"| {k} | {fmt_ci(m['spearman_rho'], m['spearman_rho_CI'])} | {m['partial_rho_area']:.3f} | "
                     f"{fmt_ci(m['AURC'], m['AURC_CI'], 4)} | {m['E_AURC']:.4f} | {m['dice@90']:.4f} | "
                     f"{m['dice@80']:.4f} | {m['dice@50']:.4f} | {m['AUROC_fail<0.8']:.3f} | {m['AUROC_fail<0.5']:.3f} |")
        any_m = next(iter(r["image"].values()))
        L += ["", f"AURC oracle = {any_m['AURC_oracle']:.4f}; AURC random = {any_m['AURC_random']:.4f}. "
              "`whole` = mean over the whole image (as in the paper); `predreg` = mean over the predicted "
              "mask dilated by 5 px (no GT used).", ""]
        if r["agreement"]:
            L += ["### C. Agreement U_EDL vs U_Ens", ""]
            for k, v in r["agreement"].items():
                L.append(f"- {k}: {json.dumps(v) if isinstance(v, list) else f'{v:.3f}'}")
            L.append("")
        if "decision" in r:
            L += ["### Decision rule", "",
                  "| Fusion | P1 best single | ΔAUROC [CI] | P1 pass | P2 best single | ΔAURC [CI] | rel. reduction | P2 pass | Worth developing |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for fz, m in r["decision"].items():
                p1 = (f"{m['P1_best_single']} | {fmt_ci(m['P1_diff_AUROC'], m['P1_diff_CI'], 4)} | {m['P1_pass']}"
                      if "P1_pass" in m else "— | — | —")
                L.append(f"| {fz} | {p1} | {m['P2_best_single']} | {fmt_ci(m['P2_diff_AURC'], m['P2_diff_CI'], 4)} | "
                         f"{m['P2_rel_reduction']:.1%} | {m['P2_pass']} | {m.get('worth_developing', '—')} |")
            L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=["full_edl", "baseline_softmax_unet"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for v in a.variants:
        results.append(analyse(v, has_edl=(v != "baseline_softmax_unet"), n_boot=a.n_boot, seed=a.seed))
        (OUT / "fusion_pilot_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, OUT / "fusion_pilot_results.md")
    log(f"done -> {OUT / 'fusion_pilot_results.md'}")


if __name__ == "__main__":
    main()
