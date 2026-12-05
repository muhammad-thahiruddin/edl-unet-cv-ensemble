#!/usr/bin/env bash
# =============================================================================
# Kaggle 2x T4 Session 2B Orchestrator: 5-Fold 2D nnU-Net v2 ResEnc-M (R9, R17)
# Official DKFZ ResEnc-M (bs=50, 250 iters/ep) + nnUNetTrainer_100epochs
# (= 1,250,000 slice views = 626 full dataset passes/fold; full PolyLR decay).
#
# Supports PART splitting so every Kaggle Commit finishes well under 12 hours:
#   PART=part1_f01      : GPU 0 = fold 0, GPU 1 = fold 1 (~7.6 h) -> saves val/test probs
#   PART=part2_f23      : GPU 0 = fold 2, GPU 1 = fold 3 (~7.6 h; parallel with part1!)
#   PART=part3_f4_merge : GPU 0 = fold 4 (4 CPU workers, ~5.5 h) + merges all 5 folds
#                         into final artifacts/predictions/nnunetv2_2d/{oof,test}.npz
#   PART=all            : All 5 folds in one run (use for MODE=debug ~6 min or vast.ai)
# =============================================================================
set -euo pipefail

export PYTHONUNBUFFERED=1

MODE="${MODE:-debug}"
PART="${PART:-all}"
DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"
NUM_PROCS="${NUM_PROCS:-2}"

if [[ "${MODE}" == "debug" ]]; then
  ARTIFACTS_ROOT="artifacts_debug"
  TRAINER="nnUNetTrainer_1epoch"
  echo "==================================================================="
  echo "  SESSION 2B (nnU-Net v2 ResEnc-M): DEBUG MODE"
  echo "  TRAINER=${TRAINER} | PART=${PART} | OUT=${ARTIFACTS_ROOT}/"
  echo "==================================================================="
elif [[ "${MODE}" == "full" ]]; then
  ARTIFACTS_ROOT="artifacts"
  TRAINER="nnUNetTrainer_100epochs"
  echo "==================================================================="
  echo "  SESSION 2B (nnU-Net v2 ResEnc-M): FULL MODE"
  echo "  TRAINER=${TRAINER} (626 passes/fold) | PART=${PART} | OUT=${ARTIFACTS_ROOT}/"
  echo "==================================================================="
else
  echo "ERROR: MODE must be 'debug' or 'full', got '${MODE}'" >&2
  exit 1
fi

case "${PART}" in
  part1_f01|part2_f23|part3_f4_merge|all) ;;
  *)
    echo "ERROR: PART must be one of part1_f01, part2_f23, part3_f4_merge, all; got '${PART}'" >&2
    exit 1
    ;;
esac

NNUNET_ROOT="${ARTIFACTS_ROOT}/nnunet"
PRED_OUT="${ARTIFACTS_ROOT}/predictions/nnunetv2_2d"
LOG_DIR="${ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}" "${NNUNET_ROOT}" "${PRED_OUT}"

N_GPUS=$(python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.device_count())")
# Give single-GPU part3_f4_merge all 4 CPU cores for faster DA throughput
EFF_PROCS="${NUM_PROCS}"
if [[ "${PART}" == "part3_f4_merge" && "${NUM_PROCS}" -lt 4 ]]; then
  CPU_CNT=$(python -c "import os; print(os.cpu_count() or 2)")
  if [[ "${CPU_CNT}" -ge 4 ]]; then
    EFF_PROCS=4
  fi
fi
echo "Detected ${N_GPUS} CUDA GPU(s), DATA_ROOT=${DATA_ROOT}, TRAINER=${TRAINER}, PART=${PART}, PROCS=${EFF_PROCS}"

# Step 1: Prepare Dataset501_BRISC2D + ResEnc-M plan + verify_dataset_integrity + custom splits_final.json
echo "=== [2B] Step 1: Preparing nnU-Net v2 ResEnc-M dataset & custom splits_final.json ==="
python scripts/06_run_nnunetv2.py \
  --config configs/session2_benchmark/nnunetv2_2d.yaml \
  --step prepare \
  --data-root "${DATA_ROOT}" \
  --nnunet-root "${NNUNET_ROOT}" \
  --pred-out-dir "${PRED_OUT}" \
  --trainer "${TRAINER}" \
  --num-processes "${EFF_PROCS}"

run_nn_step() {
  local gpu_id="$1"
  local step="$2"
  local folds="$3"
  local procs="$4"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/06_run_nnunetv2.py \
    --config configs/session2_benchmark/nnunetv2_2d.yaml \
    --step "${step}" \
    --folds "${folds}" \
    --data-root "${DATA_ROOT}" \
    --nnunet-root "${NNUNET_ROOT}" \
    --pred-out-dir "${PRED_OUT}" \
    --trainer "${TRAINER}" \
    --num-processes "${procs}"
}

last_nn_status() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "starting"
    return
  fi
  local ep dice
  ep=$(grep -E 'Epoch [0-9]+|RUN:|SKIP nnU-Net|Validation complete' "$f" 2>/dev/null | tail -n 1 || true)
  dice=$(grep -E 'Pseudo dice' "$f" 2>/dev/null | tail -n 1 | sed 's/.*Pseudo dice/Pseudo dice/' || true)
  if [[ -n "$ep" && -n "$dice" ]]; then
    echo "${ep} | ${dice}"
  elif [[ -n "$ep" ]]; then
    echo "$ep"
  else
    tail -n 1 "$f" 2>/dev/null || echo "starting"
  fi
}

run_two_gpu_pair() {
  local f_gpu0="$1"
  local f_gpu1="$2"
  local tag="$3"
  if [[ "${N_GPUS}" -ge 2 ]]; then
    (
      set -euo pipefail
      run_nn_step 0 train "${f_gpu0}" "${NUM_PROCS}"
      run_nn_step 0 predict "${f_gpu0}" "${NUM_PROCS}"
    ) > "${LOG_DIR}/s2b_${tag}_gpu0.log" 2>&1 &
    PID0=$!
    (
      set -euo pipefail
      run_nn_step 1 train "${f_gpu1}" "${NUM_PROCS}"
      run_nn_step 1 predict "${f_gpu1}" "${NUM_PROCS}"
    ) > "${LOG_DIR}/s2b_${tag}_gpu1.log" 2>&1 &
    PID1=$!

    while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
      sleep 45
      echo "--- $(date -u '+%H:%M:%S UTC') nnU-Net (${PART}) heartbeat ---"
      echo "  GPU0 (f${f_gpu0}): $(last_nn_status "${LOG_DIR}/s2b_${tag}_gpu0.log")"
      echo "  GPU1 (f${f_gpu1}): $(last_nn_status "${LOG_DIR}/s2b_${tag}_gpu1.log")"
    done

    S0=0; wait "${PID0}" || S0=$?
    S1=0; wait "${PID1}" || S1=$?
    if [[ "${S0}" -ne 0 || "${S1}" -ne 0 ]]; then
      echo "ERROR: nnU-Net v2 worker failed (GPU0=${S0}, GPU1=${S1}). Last 50 lines:" >&2
      echo "=== GPU0 LOG ===" >&2; tail -n 50 "${LOG_DIR}/s2b_${tag}_gpu0.log" >&2 || true
      echo "=== GPU1 LOG ===" >&2; tail -n 50 "${LOG_DIR}/s2b_${tag}_gpu1.log" >&2 || true
      exit 1
    fi
  else
    run_nn_step 0 train "${f_gpu0},${f_gpu1}" "${EFF_PROCS}"
    run_nn_step 0 predict "${f_gpu0},${f_gpu1}" "${EFF_PROCS}"
  fi
}

echo "=== [2B] Step 2: Training & predicting nnU-Net v2 (${PART}) ==="
if [[ "${PART}" == "part1_f01" ]]; then
  run_two_gpu_pair "0" "1" "part1"
elif [[ "${PART}" == "part2_f23" ]]; then
  run_two_gpu_pair "2" "3" "part2"
elif [[ "${PART}" == "part3_f4_merge" ]]; then
  (
    set -euo pipefail
    run_nn_step 0 train "4" "${EFF_PROCS}"
    run_nn_step 0 predict "4" "${EFF_PROCS}"
  ) > "${LOG_DIR}/s2b_part3_gpu0.log" 2>&1 &
  PID0=$!
  while kill -0 "${PID0}" 2>/dev/null; do
    sleep 45
    echo "--- $(date -u '+%H:%M:%S UTC') nnU-Net (part3 fold 4, ${EFF_PROCS} CPU workers) heartbeat ---"
    echo "  GPU0 (f4): $(last_nn_status "${LOG_DIR}/s2b_part3_gpu0.log")"
  done
  S0=0; wait "${PID0}" || S0=$?
  if [[ "${S0}" -ne 0 ]]; then
    echo "ERROR: nnU-Net v2 fold 4 failed (exit=${S0}). Last 50 lines:" >&2
    tail -n 50 "${LOG_DIR}/s2b_part3_gpu0.log" >&2 || true
    exit 1
  fi
else
  run_two_gpu_pair "0,1,2" "3,4" "all"
fi

# Step 3: Import all 5 folds into brain_uq PredictionArchive (only on part3_f4_merge or all)
if [[ "${PART}" == "part3_f4_merge" || "${PART}" == "all" ]]; then
  echo "=== [2B] Step 3: Importing all 5 folds into brain_uq PredictionArchive ==="
  python scripts/06_run_nnunetv2.py \
    --config configs/session2_benchmark/nnunetv2_2d.yaml \
    --step import \
    --data-root "${DATA_ROOT}" \
    --nnunet-root "${NNUNET_ROOT}" \
    --pred-out-dir "${PRED_OUT}" \
    --trainer "${TRAINER}" \
    --num-processes "${EFF_PROCS}"
  ls -lh "${PRED_OUT}"/*.npz
fi

echo "==================================================================="
echo "  SESSION 2B (nnU-Net v2 ResEnc-M, MODE=${MODE}, PART=${PART}) COMPLETE!"
echo "==================================================================="
