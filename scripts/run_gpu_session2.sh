#!/usr/bin/env bash
# =============================================================================
# Vast.ai GPU Session 2: Full Benchmark Training + 2D nnU-Net v2 + Single-Pass
# Clean Test Evaluation + Realistic Shifts / BraTS 2021 + Compute Benchmark.
# Prerequisite: Session 1 OOF Gate decision locked in configs/session2_benchmark/full_edl_main.yaml
# and artifacts/oof_gate/decision.json.
# Supports full auto-resume per fold / member (.done markers).
# =============================================================================
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"
OOF_DECISION="${OOF_DECISION:-artifacts/oof_gate/decision.json}"
BRATS_ROOT="${BRATS_ROOT:-}"

echo "=== [Session 2] Verifying CUDA environment ==="
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"

# 1. Core CV variants (Full EDL 3-seed, ablations, Baseline Softmax, MC Dropout, ResNet-34 EDL & Softmax)
CV_CONFIGS=(
  "configs/session2_benchmark/full_edl_main.yaml"
  "configs/session2_benchmark/ablation_dice_only.yaml"
  "configs/session2_benchmark/ablation_dice_digamma.yaml"
  "configs/session2_benchmark/baseline_softmax_pvtv2.yaml"
  "configs/session2_benchmark/mc_dropout_pvtv2.yaml"
  "configs/session2_benchmark/edl_resnet34.yaml"
  "configs/session2_benchmark/softmax_resnet34.yaml"
)

for cfg in "${CV_CONFIGS[@]}"; do
  echo "=== [Session 2] Training CV: ${cfg} ==="
  python scripts/03_train_cv.py --config "${cfg}" --data-root "${DATA_ROOT}"
done

# 2. Full-train 5-seed Deep Ensembles (Option A: fixed epochs from OOF CV Gate)
echo "=== [Session 2] Training 5-seed Deep Ensembles ==="
python scripts/04_train_deep_ensemble.py \
  --config configs/session2_benchmark/deep_ens_edl_pvtv2.yaml \
  --from-oof-gate "${OOF_DECISION}" --data-root "${DATA_ROOT}"
python scripts/04_train_deep_ensemble.py \
  --config configs/session2_benchmark/deep_ens_softmax_pvtv2.yaml \
  --from-oof-gate "${OOF_DECISION}" --data-root "${DATA_ROOT}"

# 3. Cross-plane 3-fold x 3-plane (9 models)
echo "=== [Session 2] Training Cross-Plane (3-fold x 3 planes) ==="
python scripts/05_train_cross_plane.py \
  --config configs/session2_benchmark/cross_plane_edl.yaml --data-root "${DATA_ROOT}"

# 4. 2D nnU-Net v2 (5 folds on identical splits/splits_final.json)
echo "=== [Session 2] Running 5-fold 2D nnU-Net v2 ==="
python scripts/06_run_nnunetv2.py --config configs/session2_benchmark/nnunetv2_2d.yaml --step all

# 5. Export OOF + Clean Test predictions (including 4-way TTA & MC Dropout T=20 & 3-seed Full EDL)
echo "=== [Session 2] Exporting per-member predictions ==="
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/full_edl_main.yaml --split both --seed 42 --tta
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 123
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 2026
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/baseline_softmax_pvtv2.yaml --split both --tta
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/ablation_dice_only.yaml --split test
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/ablation_dice_digamma.yaml --split test
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/deep_ens_edl_pvtv2.yaml --split test
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/deep_ens_softmax_pvtv2.yaml --split test
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/mc_dropout_pvtv2.yaml --split test --mc-dropout
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/edl_resnet34.yaml --split test
python scripts/07_predict_oof_and_test.py --config configs/session2_benchmark/softmax_resnet34.yaml --split test

# 6. Single-pass Clean Test Suite Evaluation
echo "=== [Session 2] Running Single-Pass Clean Test Suite ==="
python scripts/09_evaluate_test_suite.py \
  --pred-dir artifacts/predictions \
  --ts-json artifacts/oof_gate/temperature_scaling.json \
  --out-dir artifacts/eval

# 7. Realistic Shifts, no_tumor, Cross-Plane UQ & Optional Zero-Shot BraTS 2021
echo "=== [Session 2] Running Shift, no_tumor, Cross-Plane & External Evaluation ==="
BRATS_ARGS=()
if [[ -n "${BRATS_ROOT}" ]]; then
  BRATS_ARGS=(--brats-root "${BRATS_ROOT}")
fi
python scripts/10_evaluate_shifts_external.py \
  --configs configs/session2_benchmark/full_edl_main.yaml \
            configs/session2_benchmark/baseline_softmax_pvtv2.yaml \
            configs/session2_benchmark/deep_ens_edl_pvtv2.yaml \
            configs/session2_benchmark/mc_dropout_pvtv2.yaml \
  --cross-plane-config configs/session2_benchmark/cross_plane_edl.yaml \
  --require-torchio \
  "${BRATS_ARGS[@]}"

# 8. Standardized Compute & Latency Benchmark
echo "=== [Session 2] Running Compute & Latency Benchmark ==="
python scripts/11_benchmark_compute.py \
  --configs configs/session2_benchmark/full_edl_main.yaml \
            configs/session2_benchmark/baseline_softmax_pvtv2.yaml \
            configs/session2_benchmark/edl_resnet34.yaml \
  --out artifacts/eval/compute_benchmark.json

echo "=== [Session 2 COMPLETE] Download artifacts/eval, artifacts/eval_shifts, artifacts/oof_gate, and key checkpoints! ==="
