#!/usr/bin/env bash
# =============================================================================
# Kaggle 2x T4 Load-Balanced Session 1 Orchestrator (supports MODE=debug | full)
#
# Workload (7 required configs = 35 models; or 8 configs = 40 models w/ DEviS):
#   GPU 0 (18 models): edl_kl_002 (5), edl_kl_010 (5), edl_tbrats_kl_020 (5),
#                      edl_anneal_25 (folds 0,1,2) [+ edl_devis_cup_opt (folds 0,1)]
#   GPU 1 (17 models): edl_kl_100 (5), edl_anneal_1 (5), baseline_softmax (5),
#                      edl_anneal_25 (folds 3,4)   [+ edl_devis_cup_opt (folds 2,3,4)]
#
# Modes:
#   MODE=debug : 1 epoch, 3 batches/fold, isolated under artifacts_debug/ (~3-5 min)
#   MODE=full  : full 50 epochs (patience 10), under artifacts/ (~7.8-8.8 h on 2x T4)
#
# Clean test split is NEVER touched in Session 1 (R19 / B5).
# =============================================================================
set -euo pipefail

MODE="${MODE:-debug}"
DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"
RUN_DEVIS_CUP="${RUN_DEVIS_CUP:-0}"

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
  echo "==================================================================="
  echo "  RUNNING IN DEBUG MODE (isolated output: ${ARTIFACTS_ROOT}/)"
  echo "  1 epoch, 3 batches/fold -> verifies full 2-GPU + OOF Gate pipeline"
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
  echo "==================================================================="
  echo "  RUNNING IN FULL MODE (production output: ${ARTIFACTS_ROOT}/)"
  echo "  Full 5-fold CV (max 50 epochs, patience 10) on 2x T4 load-balanced"
  echo "==================================================================="
else
  echo "ERROR: MODE must be 'debug' or 'full', got '${MODE}'" >&2
  exit 1
fi

LOG_DIR="${ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

# Detect GPU count
N_GPUS=$(python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.device_count())")
echo "Detected ${N_GPUS} CUDA GPU(s), DATA_ROOT=${DATA_ROOT}, RUN_DEVIS_CUP=${RUN_DEVIS_CUP}"

run_train() {
  local gpu_id="$1"
  local cfg="$2"
  local folds="$3"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/03_train_cv.py \
    --config "${cfg}" \
    --folds "${folds}" \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "${EXTRA_TRAIN_ARGS[@]}"
}

run_oof() {
  local gpu_id="$1"
  local cfg="$2"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/07_predict_oof_and_test.py \
    --config "${cfg}" \
    --split oof \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "${EXTRA_PRED_ARGS[@]}"
}

gpu0_worker() {
  set -euo pipefail
  echo "[GPU 0] Starting queue (18 models; 20 with DEviS)..."
  for cfg in \
    "configs/session1_kl_sweep/edl_kl_002.yaml" \
    "configs/session1_kl_sweep/edl_kl_010.yaml" \
    "configs/session1_kl_sweep/edl_tbrats_kl_020.yaml"; do
    echo "[GPU 0] Training 5 folds: ${cfg}"
    run_train 0 "${cfg}" "0,1,2,3,4"
    echo "[GPU 0] Exporting OOF: ${cfg}"
    run_oof 0 "${cfg}"
  done

  echo "[GPU 0] Training folds 0,1,2: edl_anneal_25.yaml"
  run_train 0 "configs/session1_kl_sweep/edl_anneal_25.yaml" "0,1,2"

  if [[ "${RUN_DEVIS_CUP}" == "1" ]]; then
    echo "[GPU 0] Training folds 0,1: edl_devis_cup_opt.yaml"
    run_train 0 "configs/session1_kl_sweep/edl_devis_cup_opt.yaml" "0,1"
  fi
  echo "[GPU 0] Queue complete!"
}

gpu1_worker() {
  set -euo pipefail
  local dev="${1:-1}"
  echo "[GPU ${dev}] Starting queue (17 models; 20 with DEviS)..."
  for cfg in \
    "configs/session1_kl_sweep/edl_kl_100.yaml" \
    "configs/session1_kl_sweep/edl_anneal_1.yaml" \
    "configs/session2_benchmark/baseline_softmax_pvtv2.yaml"; do
    echo "[GPU ${dev}] Training 5 folds: ${cfg}"
    run_train "${dev}" "${cfg}" "0,1,2,3,4"
    echo "[GPU ${dev}] Exporting OOF: ${cfg}"
    run_oof "${dev}" "${cfg}"
  done

  echo "[GPU ${dev}] Training folds 3,4: edl_anneal_25.yaml"
  run_train "${dev}" "configs/session1_kl_sweep/edl_anneal_25.yaml" "3,4"

  if [[ "${RUN_DEVIS_CUP}" == "1" ]]; then
    echo "[GPU ${dev}] Training folds 2,3,4: edl_devis_cup_opt.yaml"
    run_train "${dev}" "configs/session1_kl_sweep/edl_devis_cup_opt.yaml" "2,3,4"
  fi
  echo "[GPU ${dev}] Queue complete!"
}

if [[ "${N_GPUS}" -ge 2 ]]; then
  echo "Launching parallel workers on GPU 0 and GPU 1..."
  gpu0_worker > "${LOG_DIR}/gpu0.log" 2>&1 &
  PID0=$!
  gpu1_worker 1 > "${LOG_DIR}/gpu1.log" 2>&1 &
  PID1=$!

  # Periodically print latest informative log line of each GPU while both run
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
  while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
    sleep 30
    echo "--- $(date -u '+%H:%M:%S UTC') progress heartbeat ---"
    echo "  GPU0: $(last_status "${LOG_DIR}/gpu0.log")"
    echo "  GPU1: $(last_status "${LOG_DIR}/gpu1.log")"
  done

  STATUS0=0; wait "${PID0}" || STATUS0=$?
  STATUS1=0; wait "${PID1}" || STATUS1=$?
  if [[ "${STATUS0}" -ne 0 || "${STATUS1}" -ne 0 ]]; then
    echo "ERROR: GPU worker failed (GPU0=${STATUS0}, GPU1=${STATUS1}). Last 40 lines of logs:" >&2
    echo "=== GPU0 LOG ===" >&2; tail -n 40 "${LOG_DIR}/gpu0.log" >&2 || true
    echo "=== GPU1 LOG ===" >&2; tail -n 40 "${LOG_DIR}/gpu1.log" >&2 || true
    exit 1
  fi
else
  echo "WARNING: Only 1 GPU detected; running both queues sequentially on GPU 0."
  gpu0_worker
  gpu1_worker 0
fi

# Export OOF for the split-fold variants now that all 5 folds exist
echo "Exporting OOF for split-fold variant(s)..."
run_oof 0 "configs/session1_kl_sweep/edl_anneal_25.yaml"
if [[ "${RUN_DEVIS_CUP}" == "1" ]]; then
  run_oof 0 "configs/session1_kl_sweep/edl_devis_cup_opt.yaml"
fi

# Run OOF CV Protocol Selection Gate (STRICTLY OOF-ONLY; NO TEST SET ACCESS)
echo "Running OOF CV Protocol Selection Gate (08_select_oof_protocol.py)..."
python scripts/08_select_oof_protocol.py \
  --oof-dir "${ARTIFACTS_ROOT}/predictions" \
  --runs-dir "${ARTIFACTS_ROOT}/runs" \
  --out-dir "${ARTIFACTS_ROOT}/oof_gate"

echo "==================================================================="
echo "  SESSION 1 (${MODE}) COMPLETE!"
echo "  OOF Gate decision: ${ARTIFACTS_ROOT}/oof_gate/decision.json"
echo "==================================================================="
cat "${ARTIFACTS_ROOT}/oof_gate/decision.json"
