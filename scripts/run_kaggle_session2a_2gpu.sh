#!/usr/bin/env bash
# =============================================================================
# Kaggle 2x T4 Session 2A Orchestrator: Core CV Benchmark (35 new models)
# Reuses 10 Session 1 checkpoints in MODE=full:
#   - baseline_softmax_pvtv2 (seed 42, 5 folds)
#   - full_edl_main (seed 42, 5 folds copied from s1_edl_tbrats_kl_020)
#
# Load-balanced 2x T4 workload (MODE=full ~5.0-5.8 h):
#   GPU 0 (18 models): full_edl_main seed 123 (5), ablation_dice_only (5),
#                      edl_resnet34 (5), mc_dropout_pvtv2 folds 0,1,2 (3)
#   GPU 1 (17 models): full_edl_main seed 2026 (5), ablation_dice_digamma (5),
#                      softmax_resnet34 (5), mc_dropout_pvtv2 folds 3,4 (2)
#
# Post-training exports: clean test.npz for all 7 variants (+ 4-way TTA for
# full_edl_main & baseline_softmax_pvtv2, + MC Dropout T=20).
# =============================================================================
set -euo pipefail

MODE="${MODE:-debug}"
DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"

if [[ "${MODE}" == "debug" ]]; then
  ARTIFACTS_ROOT="artifacts_debug"
  EXTRA_TRAIN_ARGS=(
    --override training.max_epochs=1
    --override training.debug_max_batches=3
    --override data.cache_in_ram=false
    --override data.num_workers=2
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  EXTRA_PRED_ARGS=(
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  MC_PRED_ARGS=(
    --override inference.mc_dropout_passes=2
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  echo "==================================================================="
  echo "  SESSION 2A: DEBUG MODE (isolated output: ${ARTIFACTS_ROOT}/)"
  echo "  1 epoch, 3 batches/fold -> verifies full 2A 2-GPU pipeline"
  echo "==================================================================="
elif [[ "${MODE}" == "full" ]]; then
  ARTIFACTS_ROOT="artifacts"
  EXTRA_TRAIN_ARGS=(
    --override data.cache_in_ram=true
    --override data.num_workers=2
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  EXTRA_PRED_ARGS=(
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  MC_PRED_ARGS=(
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  echo "==================================================================="
  echo "  SESSION 2A: FULL MODE (production output: ${ARTIFACTS_ROOT}/)"
  echo "  35 new CV models + 10 reused S1 checkpoints on 2x T4 (~5-6 h)"
  echo "==================================================================="
else
  echo "ERROR: MODE must be 'debug' or 'full', got '${MODE}'" >&2
  exit 1
fi

LOG_DIR="${ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

N_GPUS=$(python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.device_count())")
echo "Detected ${N_GPUS} CUDA GPU(s), DATA_ROOT=${DATA_ROOT}"

run_train() {
  local gpu_id="$1"
  local cfg="$2"
  local seeds="$3"
  local folds="$4"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/03_train_cv.py \
    --config "${cfg}" \
    --seeds "${seeds}" \
    --folds "${folds}" \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "${EXTRA_TRAIN_ARGS[@]}"
}

run_pred() {
  local gpu_id="$1"
  shift
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/07_predict_oof_and_test.py \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "$@"
}

gpu0_worker() {
  set -euo pipefail
  echo "[GPU 0] Starting Session 2A queue..."
  # Ensure full_edl_main seed 42 exists (auto-skipped in full mode if restored from Session 1!)
  echo "[GPU 0] Checking/training full_edl_main seed 42 (skipped if S1 restored)..."
  run_train 0 "configs/session2_benchmark/full_edl_main.yaml" "42" "0,1,2,3,4"

  echo "[GPU 0] Training full_edl_main seed 123 (5 folds)..."
  run_train 0 "configs/session2_benchmark/full_edl_main.yaml" "123" "0,1,2,3,4"
  echo "[GPU 0] Exporting test.npz: full_edl_main seed 123"
  run_pred 0 --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 123 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU 0] Training ablation_dice_only (5 folds)..."
  run_train 0 "configs/session2_benchmark/ablation_dice_only.yaml" "42" "0,1,2,3,4"
  echo "[GPU 0] Exporting test.npz: ablation_dice_only"
  run_pred 0 --config configs/session2_benchmark/ablation_dice_only.yaml --split test --seed 42 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU 0] Training edl_resnet34 (5 folds)..."
  run_train 0 "configs/session2_benchmark/edl_resnet34.yaml" "42" "0,1,2,3,4"
  echo "[GPU 0] Exporting test.npz: edl_resnet34"
  run_pred 0 --config configs/session2_benchmark/edl_resnet34.yaml --split test --seed 42 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU 0] Training mc_dropout_pvtv2 folds 0,1,2..."
  run_train 0 "configs/session2_benchmark/mc_dropout_pvtv2.yaml" "42" "0,1,2"
  echo "[GPU 0] Queue complete!"
}

gpu1_worker() {
  set -euo pipefail
  local dev="${1:-1}"
  echo "[GPU ${dev}] Starting Session 2A queue..."
  # Ensure baseline_softmax_pvtv2 seed 42 exists (auto-skipped in full mode if restored from Session 1!)
  echo "[GPU ${dev}] Checking/training baseline_softmax_pvtv2 seed 42 (skipped if S1 restored)..."
  run_train "${dev}" "configs/session2_benchmark/baseline_softmax_pvtv2.yaml" "42" "0,1,2,3,4"

  echo "[GPU ${dev}] Training full_edl_main seed 2026 (5 folds)..."
  run_train "${dev}" "configs/session2_benchmark/full_edl_main.yaml" "2026" "0,1,2,3,4"
  echo "[GPU ${dev}] Exporting test.npz: full_edl_main seed 2026"
  run_pred "${dev}" --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 2026 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU ${dev}] Training ablation_dice_digamma (5 folds)..."
  run_train "${dev}" "configs/session2_benchmark/ablation_dice_digamma.yaml" "42" "0,1,2,3,4"
  echo "[GPU ${dev}] Exporting test.npz: ablation_dice_digamma"
  run_pred "${dev}" --config configs/session2_benchmark/ablation_dice_digamma.yaml --split test --seed 42 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU ${dev}] Training softmax_resnet34 (5 folds)..."
  run_train "${dev}" "configs/session2_benchmark/softmax_resnet34.yaml" "42" "0,1,2,3,4"
  echo "[GPU ${dev}] Exporting test.npz: softmax_resnet34"
  run_pred "${dev}" --config configs/session2_benchmark/softmax_resnet34.yaml --split test --seed 42 "${EXTRA_PRED_ARGS[@]}"

  echo "[GPU ${dev}] Training mc_dropout_pvtv2 folds 3,4..."
  run_train "${dev}" "configs/session2_benchmark/mc_dropout_pvtv2.yaml" "42" "3,4"
  echo "[GPU ${dev}] Queue complete!"
}

last_status() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "starting"
    return
  fi
  local line
  line=$(grep -E '\| INFO|\[GPU|Exported|Queue complete' "$f" 2>/dev/null | tail -n 1 || true)
  if [[ -n "$line" ]]; then
    echo "$line"
  else
    tail -n 1 "$f" 2>/dev/null || echo "starting"
  fi
}

if [[ "${N_GPUS}" -ge 2 ]]; then
  echo "Launching parallel Session 2A workers on GPU 0 and GPU 1..."
  gpu0_worker > "${LOG_DIR}/s2a_gpu0.log" 2>&1 &
  PID0=$!
  gpu1_worker 1 > "${LOG_DIR}/s2a_gpu1.log" 2>&1 &
  PID1=$!

  while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
    sleep 30
    echo "--- $(date -u '+%H:%M:%S UTC') progress heartbeat ---"
    echo "  GPU0: $(last_status "${LOG_DIR}/s2a_gpu0.log")"
    echo "  GPU1: $(last_status "${LOG_DIR}/s2a_gpu1.log")"
  done

  STATUS0=0; wait "${PID0}" || STATUS0=$?
  STATUS1=0; wait "${PID1}" || STATUS1=$?
  if [[ "${STATUS0}" -ne 0 || "${STATUS1}" -ne 0 ]]; then
    echo "ERROR: Session 2A worker failed (GPU0=${STATUS0}, GPU1=${STATUS1}). Last 40 lines:" >&2
    echo "=== GPU0 LOG ===" >&2; tail -n 40 "${LOG_DIR}/s2a_gpu0.log" >&2 || true
    echo "=== GPU1 LOG ===" >&2; tail -n 40 "${LOG_DIR}/s2a_gpu1.log" >&2 || true
    exit 1
  fi
else
  echo "WARNING: Only 1 GPU detected; running Session 2A queues sequentially on GPU 0."
  gpu0_worker
  gpu1_worker 0
fi

# Post-parallel exports requiring all 5 folds or TTA/MC Dropout
echo "Exporting test + 4-way TTA + MC Dropout T=20 archives..."
if [[ "${N_GPUS}" -ge 2 ]]; then
  (
    set -euo pipefail
    run_pred 0 --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 42 --tta "${EXTRA_PRED_ARGS[@]}"
    run_pred 0 --config configs/session2_benchmark/baseline_softmax_pvtv2.yaml --split test --seed 42 --tta "${EXTRA_PRED_ARGS[@]}"
  ) > "${LOG_DIR}/s2a_export_gpu0.log" 2>&1 &
  EP0=$!
  (
    set -euo pipefail
    run_pred 1 --config configs/session2_benchmark/mc_dropout_pvtv2.yaml --split test --seed 42 --mc-dropout "${MC_PRED_ARGS[@]}"
  ) > "${LOG_DIR}/s2a_export_gpu1.log" 2>&1 &
  EP1=$!
  E0=0; wait "${EP0}" || E0=$?
  E1=0; wait "${EP1}" || E1=$?
  cat "${LOG_DIR}/s2a_export_gpu0.log" "${LOG_DIR}/s2a_export_gpu1.log"
  if [[ "${E0}" -ne 0 || "${E1}" -ne 0 ]]; then
    echo "ERROR: Export failed (GPU0=${E0}, GPU1=${E1})" >&2
    exit 1
  fi
else
  run_pred 0 --config configs/session2_benchmark/full_edl_main.yaml --split test --seed 42 --tta "${EXTRA_PRED_ARGS[@]}"
  run_pred 0 --config configs/session2_benchmark/baseline_softmax_pvtv2.yaml --split test --seed 42 --tta "${EXTRA_PRED_ARGS[@]}"
  run_pred 0 --config configs/session2_benchmark/mc_dropout_pvtv2.yaml --split test --seed 42 --mc-dropout "${MC_PRED_ARGS[@]}"
fi

echo "==================================================================="
echo "  SESSION 2A (${MODE}) COMPLETE!"
echo "  Predictions exported under: ${ARTIFACTS_ROOT}/predictions/"
echo "==================================================================="
ls -lh "${ARTIFACTS_ROOT}"/predictions/*/test.npz
