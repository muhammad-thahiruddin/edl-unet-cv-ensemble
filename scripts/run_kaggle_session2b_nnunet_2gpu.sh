#!/usr/bin/env bash
# =============================================================================
# Kaggle 2x T4 Session 2B Orchestrator: 5-Fold 2D nnU-Net v2 (R9, R17)
# 100% independent of Session 2A (can run in parallel on a second Kaggle tab!).
#
# Uses EXACT cluster-disjoint splits/splits_final.json & 256x256 preprocessing.
#   MODE=debug : nnUNetTrainer_1epoch (5 folds, ~5-8 min) -> artifacts_debug/
#   MODE=full  : nnUNetTrainer (1000 epochs/fold, 3 folds GPU0 + 2 folds GPU1, ~4.5-5.7 h) -> artifacts/
# =============================================================================
set -euo pipefail

MODE="${MODE:-debug}"
DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"
NUM_PROCS="${NUM_PROCS:-2}"

if [[ "${MODE}" == "debug" ]]; then
  ARTIFACTS_ROOT="artifacts_debug"
  TRAINER="nnUNetTrainer_1epoch"
  echo "==================================================================="
  echo "  SESSION 2B (nnU-Net v2): DEBUG MODE (${TRAINER}, ${ARTIFACTS_ROOT}/)"
  echo "==================================================================="
elif [[ "${MODE}" == "full" ]]; then
  ARTIFACTS_ROOT="artifacts"
  TRAINER="nnUNetTrainer"
  echo "==================================================================="
  echo "  SESSION 2B (nnU-Net v2): FULL MODE (${TRAINER}, 1000 ep/fold)"
  echo "  Parallel 2x T4: GPU 0 = folds 0,1,2 | GPU 1 = folds 3,4 (~5 h)"
  echo "==================================================================="
else
  echo "ERROR: MODE must be 'debug' or 'full', got '${MODE}'" >&2
  exit 1
fi

NNUNET_ROOT="${ARTIFACTS_ROOT}/nnunet"
PRED_OUT="${ARTIFACTS_ROOT}/predictions/nnunetv2_2d"
LOG_DIR="${ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}" "${NNUNET_ROOT}" "${PRED_OUT}"

N_GPUS=$(python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.device_count())")
echo "Detected ${N_GPUS} CUDA GPU(s), DATA_ROOT=${DATA_ROOT}, TRAINER=${TRAINER}, NUM_PROCS=${NUM_PROCS}"

# Step 1: Prepare Dataset501_BRISC2D + verify_dataset_integrity + install exact splits_final.json
echo "=== [2B] Step 1/4: Preparing nnU-Net v2 dataset & custom splits_final.json ==="
python scripts/06_run_nnunetv2.py \
  --config configs/session2_benchmark/nnunetv2_2d.yaml \
  --step prepare \
  --data-root "${DATA_ROOT}" \
  --nnunet-root "${NNUNET_ROOT}" \
  --pred-out-dir "${PRED_OUT}" \
  --trainer "${TRAINER}" \
  --num-processes "${NUM_PROCS}"

# Step 2: Train 5 folds in parallel (GPU 0: 0,1,2 | GPU 1: 3,4)
echo "=== [2B] Step 2/4: Training 5-fold 2D nnU-Net v2 ==="
run_nn_step() {
  local gpu_id="$1"
  local step="$2"
  local folds="$3"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/06_run_nnunetv2.py \
    --config configs/session2_benchmark/nnunetv2_2d.yaml \
    --step "${step}" \
    --folds "${folds}" \
    --data-root "${DATA_ROOT}" \
    --nnunet-root "${NNUNET_ROOT}" \
    --pred-out-dir "${PRED_OUT}" \
    --trainer "${TRAINER}" \
    --num-processes "${NUM_PROCS}"
}

last_nn_status() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "starting"
    return
  fi
  local line
  line=$(grep -E 'Epoch [0-9]+|Pseudo dice|SKIP nnU-Net|RUN:|Validation complete' "$f" 2>/dev/null | tail -n 1 || true)
  if [[ -n "$line" ]]; then
    echo "$line"
  else
    tail -n 1 "$f" 2>/dev/null || echo "starting"
  fi
}

if [[ "${N_GPUS}" -ge 2 ]]; then
  (
    set -euo pipefail
    run_nn_step 0 train "0,1,2"
    run_nn_step 0 predict "0,1,2"
  ) > "${LOG_DIR}/s2b_nnunet_gpu0.log" 2>&1 &
  PID0=$!
  (
    set -euo pipefail
    run_nn_step 1 train "3,4"
    run_nn_step 1 predict "3,4"
  ) > "${LOG_DIR}/s2b_nnunet_gpu1.log" 2>&1 &
  PID1=$!

  while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
    sleep 45
    echo "--- $(date -u '+%H:%M:%S UTC') nnU-Net progress heartbeat ---"
    echo "  GPU0 (f0,1,2): $(last_nn_status "${LOG_DIR}/s2b_nnunet_gpu0.log")"
    echo "  GPU1 (f3,4)  : $(last_nn_status "${LOG_DIR}/s2b_nnunet_gpu1.log")"
  done

  S0=0; wait "${PID0}" || S0=$?
  S1=0; wait "${PID1}" || S1=$?
  if [[ "${S0}" -ne 0 || "${S1}" -ne 0 ]]; then
    echo "ERROR: nnU-Net v2 worker failed (GPU0=${S0}, GPU1=${S1}). Last 50 lines:" >&2
    echo "=== GPU0 LOG ===" >&2; tail -n 50 "${LOG_DIR}/s2b_nnunet_gpu0.log" >&2 || true
    echo "=== GPU1 LOG ===" >&2; tail -n 50 "${LOG_DIR}/s2b_nnunet_gpu1.log" >&2 || true
    exit 1
  fi
else
  run_nn_step 0 train "0,1,2,3,4"
  run_nn_step 0 predict "0,1,2,3,4"
fi

# Step 3/4: Import per-fold validation & test probabilities into PredictionArchive (.npz)
echo "=== [2B] Step 4/4: Importing nnU-Net v2 probabilities into brain_uq PredictionArchive ==="
python scripts/06_run_nnunetv2.py \
  --config configs/session2_benchmark/nnunetv2_2d.yaml \
  --step import \
  --data-root "${DATA_ROOT}" \
  --nnunet-root "${NNUNET_ROOT}" \
  --pred-out-dir "${PRED_OUT}" \
  --trainer "${TRAINER}" \
  --num-processes "${NUM_PROCS}"

echo "==================================================================="
echo "  SESSION 2B (nnU-Net v2, ${MODE}) COMPLETE!"
echo "==================================================================="
ls -lh "${PRED_OUT}"/*.npz
