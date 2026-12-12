# `brain_uq` — Evidential Deep Learning and Ensemble Uncertainty Quantification for 2D Brain Tumor MRI Segmentation

Official code and reproducibility repository for the manuscript:

> **Evidential Deep Learning and Ensemble Uncertainty Quantification for 2D Brain Tumor MRI Segmentation: An Overlap-Controlled Benchmark**
> Muhammad Thahiruddin, Moh. Fajar, Amaliyatul Hasanah, and Moh. Kholid
> *International Journal of Imaging Systems and Technology* (IJIST, Wiley; Manuscript ID: `IMA-26-04567`, Round 1 Major Revision).

---

## Overview

This repository provides a leakage-controlled benchmark comparing **Evidential Deep Learning (EDL, TBraTS-2D)**, **5-fold cross-validation ensembles**, **full-train 5-seed Deep Ensembles**, **out-of-fold (OOF) post-hoc temperature scaling**, **MC Dropout ($T=20$)**, **4-way flip TTA**, **ResNet-34 CNN controls**, and **5-fold 2D nnU-Net v2 (ResEnc-M)** on identical deduplicated, flip-invariant MobileNetV3 cluster-disjoint splits of **BRISC** (Figshare DOI: `10.6084/m9.figshare.30533120`), alongside:

- **1,197 unique tumor-free (`no_tumor`) slices** for false-positive rate and FP-vs-TN uncertainty auditing;
- **21 deterministic shift regimes** (Gaussian noise, four TorchIO MRI physics artifacts $\times 3$ severities, gamma contrast, $2\times/4\times$ downsampling);
- **$3 \times 3$ cross-plane generalization and off-plane UQ** (3-fold plane-specific ensembles); and
- **Zero-shot external validation on BraTS 2021** (148 qualifying patients, 885 axial slices across T1ce, FLAIR, and T2 with verified zero overlap: $\max s_{ij} = 0.7158 < 0.85$).

> **Version history:**
> - **`v2.0-ijist-revision` (`v2-revision` branch, `brain_uq` v2.0):** Clean-slate codebase, cluster-disjoint splits, OOF selection gate, and complete benchmark for the IJIST Round 1 Major Revision.
> - **`v1.0-ijist-initial-submission` (tag) / `archive/v1-submission` (branch):** Frozen snapshot of the initial submission codebase (`cv_ensemble` v0.1).

---

## Key Clean-Split Benchmark Results (`N = 623` Test Slices, 344 Clusters)

| Method (5-fold CV unless noted) | Per-Image Dice | Pooled Dice | $\mathrm{ECE}_G$ | $\mathrm{ECE}_{\mathrm{ROI}}$ | $\mathrm{NLL}_{\mathrm{ROI}}$ | $\mathrm{AURC}_p$ | QU-BraTS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full EDL (TBraTS-2D, seed 42)** | $0.8256 \pm 0.1631$ | 0.8544 | 0.0556 | 0.0236 | 0.2683 | **0.1125** ($U_{\mathrm{EDL}}$) / 0.1163 ($H$) | **0.9238** ($U_{\mathrm{Ens}}$) |
| Full EDL (5-seed Deep Ensemble) | $0.8244 \pm 0.1625$ | 0.8519 | 0.0575 | 0.0264 | 0.2757 | 0.1144 ($U_{\mathrm{EDL}}$) / 0.1182 ($H$) | **0.9250** ($U_{\mathrm{Ens}}$) |
| Baseline (Softmax + Dice + CE) | $0.8243 \pm 0.1753$ | 0.8541 | 0.0026 | 0.0605 | 0.3246 | 0.1458 ($H$) | 0.9158 ($U_{\mathrm{Ens}}$) |
| Baseline + TS ($T_{\mathrm{tumor}} = 2.5410$) | $0.8235 \pm 0.1775$ | 0.8538 | 0.0314 | **0.0224** | **0.2493** | 0.1515 ($H$) | 0.8224 ($H$) |
| MC Dropout ($T=20$) | **$0.8296 \pm 0.1603$** | 0.8580 | 0.0025 | 0.0586 | 0.3149 | 0.1244 ($H$) | 0.8928 ($H$) |
| 2D nnU-Net v2 (ResEnc-M) | $0.8278 \pm 0.1699$ | 0.8568 | 0.0036 | 0.0743 | 0.4419 | 0.1310 ($H$) | 0.9208 ($U_{\mathrm{Ens}}$) |
| ResNet-34 (EDL) | $0.8162 \pm 0.1791$ | 0.8528 | 0.0542 | 0.0266 | 0.2701 | 0.1569 ($H$) | 0.8556 ($H$) |

- **Zero-shot BraTS 2021 (Full EDL):** T1ce Dice `0.8517` (OOD AUROC `0.6128`), FLAIR Dice `0.6755` (OOD AUROC `0.7618`), T2 Dice `0.5971` (OOD AUROC `0.8264`).
- **MRI Motion Shift (Moderate):** Full EDL $U_{\mathrm{EDL}}$ OOD AUROC `0.6610` vs. Baseline Softmax $H$ `0.4490` and MC Dropout $H$ `0.4395` (DeLong $p = 6.3 \times 10^{-20}$ vs. $U_{\mathrm{Ens}}$).
- **Tumor-Free (`no_tumor`, `N = 1,197`):** Slice FPR `65.16%` (Full EDL) vs. `52.88%` (Baseline Softmax), with FP-vs-TN AUROC `0.8052` ($U_{\mathrm{EDL}}$) / `0.8297` ($1 - \bar{p}_{\max}$).

---

## Repository Layout

- `src/brain_uq/` — Core Python package (two-stage deduplication & flip-invariant MobileNetV3 clustering, unified aspect-ratio-preserving preprocessing, models, TBraTS-2D/EDL/Softmax losses, resumable trainers, per-member inference, post-hoc OOF temperature scaling, 100%-pixel streaming metrics, TOST & cluster-bootstrap statistics, Okabe–Ito plotting, and LaTeX/Markdown table generators).
- `splits/` — Committed deterministic reproducibility manifests:
  - `duplicate_audit.csv` — Complete 4,793-slice BRISC deduplication & empirical mask-consistency audit (1,676 excluded redundant copies).
  - `splits_clean.csv` — Deduplicated, flip-invariant cluster-disjoint BRISC split (3,117 tumor-bearing slices; 1,723 clusters; 2,494 train across 5 folds / 623 test).
  - `splits_final.json` — Exact 5-fold CV split synchronized directly into 2D nnU-Net v2.
  - `no_tumor_clean.csv` — 1,197 deduplicated BRISC tumor-free slices (zero overlap with segmentation slices).
  - `brats2021_eval.csv` — 885 zero-shot external BraTS 2021 slices (148 patients $\times$ T1ce/FLAIR/T2) with per-slice `max_cos_to_brisc`.
  - `official_leakage_audit.json` — Official-split overlap stratification audit ($-11.14$ pp EDL / $-11.44$ pp Softmax Dice drop, $3.18\times$–$4.39\times$ epistemic variance ratio).
- `configs/` — Hierarchical YAML configs (`base.yaml`, `session1_kl_sweep/`, `session2_benchmark/`).
- `scripts/` — Numbered CLI entrypoints (`01`–`12`) and resumable dual-GPU runner scripts.
- `notebooks/` — Clean Kaggle template runner notebooks (`kaggle_session*.ipynb`).
- `tests/` — CPU-runnable unit & 1-epoch end-to-end smoke test suite (`pytest`).

---

## Installation & Testing

```bash
# Core + development tools (local CPU audit, unit tests, figure & table generation)
pip install -e ".[dev]"

# Full cloud GPU environment (adds TorchIO/NiBabel, fvcore FLOPs benchmark, nnU-Net v2)
pip install -e ".[dev,mri,bench,nnunet]"

# Run full unit & smoke test suite
pytest -q
```

> **Note for NVIDIA Blackwell GPUs (e.g., RTX 5060 Ti `sm_120`):** use a Docker environment with PyTorch >= 2.7 and CUDA >= 12.8.

---

## Reproducibility & Data Availability

- All model-selection decisions (KL weight & annealing sweep, TBraTS-2D selection, OOF temperature scalars $T_{\mathrm{global}} = 1.3880$ and $T_{\mathrm{tumor}} = 2.5410$, spatial aggregation, fusion controls, and Deep Ensemble fixed epoch budgets: 35 EDL / 24 Softmax) are locked strictly via the programmatic OOF selection gate (`scripts/08_select_oof_protocol.py`) prior to a single final evaluation on the held-out clean test set (`scripts/09_evaluate_test_suite.py`).
- **Source datasets:** BRISC (Figshare DOI `10.6084/m9.figshare.30533120`, CC BY 4.0) and RSNA-ASNR-MICCAI BraTS 2021 (Synapse/Kaggle).
- **Zenodo archival:** Permanent archival of trained checkpoints and split tables will be linked upon publication alongside GitHub release tag `v2.0-ijist-revision`.
