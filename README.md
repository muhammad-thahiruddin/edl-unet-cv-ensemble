# `brain_uq` — Uncertainty Quantification Benchmark for 2D Brain Tumor MRI Segmentation

Leakage-controlled empirical benchmark comparing Evidential Deep Learning (EDL), cross-validation ensembles, full-train deep ensembles, post-hoc calibrated softmax baselines, MC Dropout, test-time augmentation, and 2D nnU-Net v2 on deduplicated cluster-disjoint splits of BRISC2025, with realistic MRI artifact stress tests, tumor-free (`no_tumor`) false-positive evaluation, cross-plane shift analysis, and zero-shot external validation on BraTS 2021.

> **Version history:**
> - **`v2-revision` (`brain_uq` v2.0):** Clean-slate architecture built for the IJIST major revision (manuscript IMA-26-04567).
> - **`v1.0-ijist-initial-submission` (tag) / `archive/v1-submission` (branch):** Frozen snapshot of the initial submission codebase (`cv_ensemble` v0.1).

## Repository Layout

- `src/brain_uq/` — Core Python package (data audit, unified aspect-ratio-preserving preprocessing, models, losses, resumable trainers, per-member inference, post-hoc OOF calibration, metrics, statistics, plotting, and LaTeX/Markdown table reporting).
- `splits/` — Committed reproducibility manifests (`duplicate_audit.csv`, `splits_clean.csv`, `splits_final.json` for nnU-Net v2, `no_tumor_clean.csv`, `brats2021_eval.csv`, and `official_leakage_audit.json`).
- `configs/` — Hierarchical YAML experiment configs (`base.yaml`, `session1_kl_sweep/`, `session2_benchmark/`).
- `scripts/` — Numbered CLI entrypoints (`01`–`12`) and resumable cloud-GPU orchestrators (`run_gpu_session1.sh`, `run_gpu_session2.sh`).
- `tests/` — CPU-runnable unit & 1-epoch end-to-end smoke test suite (`pytest`).

## Installation

```bash
# Core + development tools (local CPU audit, tests, plotting)
pip install -e ".[dev]"

# Full cloud GPU environment (adds TorchIO/NiBabel, FLOPs benchmark, nnU-Net v2)
pip install -e ".[dev,mri,bench,nnunet]"
```

> **Note for NVIDIA Blackwell GPUs (e.g., RTX 5060 Ti `sm_120`):** use a Docker environment with PyTorch >= 2.7 and CUDA >= 12.8.

## Reproducibility & Artifacts

- All revision design choices (KL weight & annealing sweep, post-hoc Temperature Scaling, aggregation choice, fusion controls, and Deep Ensemble stopping epochs) are locked strictly on out-of-fold validation predictions (`scripts/08_select_oof_protocol.py`); the clean test split is evaluated once at the end (`scripts/09_evaluate_test_suite.py`).
- **Zenodo archive (trained checkpoints, splits, and seeds):** *DOI to be added upon final revision release (`v2.0-ijist-revision`).*
