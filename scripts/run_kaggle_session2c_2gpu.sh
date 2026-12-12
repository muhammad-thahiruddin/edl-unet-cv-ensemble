#!/usr/bin/env bash
# =============================================================================
# Kaggle 2x T4 Session 2C Orchestrator:
#   1. 5-seed Deep Ensembles (EDL fixed_epochs=35 & Softmax fixed_epochs=24)
#   2. Cross-Plane 3-fold x 3-plane EDL (9 models)
#   3. Single-Pass Clean Test Suite (09_evaluate_test_suite.py across ALL models
#      including nnU-Net v2, TS-global, TS-tumor, TTA-4, MC Dropout T=20, 3-seed)
#   4. Realistic Shifts (TorchIO MRI artifacts + Gaussian + DeLong + S/u),
#      BRISC no_tumor (1,197 slices), Cross-Plane 3x3 UQ, & optional BraTS 2021
#   5. Standardized GPU Compute & Latency Benchmark (11_benchmark_compute.py)
#
# Estimated wall-clock on 2x T4 (MODE=full): ~3.5-4.5 hours.
# =============================================================================
set -euo pipefail

MODE="${MODE:-debug}"
DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"
BRATS_ROOT="${BRATS_ROOT:-}"

if [[ "${MODE}" == "debug" ]]; then
  ARTIFACTS_ROOT="artifacts_debug"
  EXTRA_TRAIN_ARGS=(
    --override training.max_epochs=1
    --override training.debug_max_batches=3
    --override data.cache_in_ram=false
    --override data.num_workers=2
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  DE_EPOCHS_EDL=1
  DE_EPOCHS_SM=1
  EXTRA_PRED_ARGS=(--override paths.artifacts_root="${ARTIFACTS_ROOT}")
  N_BOOTSTRAP=30
  SHIFT_EXTRA_ARGS=(--shifts "gaussian_010,tio_motion_mild" --debug-max-samples 16 --override inference.mc_dropout_passes=2)
  BENCH_WARMUP=3
  BENCH_RUNS=10
  echo "==================================================================="
  echo "  SESSION 2C: DEBUG MODE (isolated output: ${ARTIFACTS_ROOT}/)"
  echo "  Verifies Deep Ens, Cross-Plane, Eval 09, TorchIO Shifts 10 & Bench 11"
  echo "==================================================================="
elif [[ "${MODE}" == "full" ]]; then
  ARTIFACTS_ROOT="artifacts"
  EXTRA_TRAIN_ARGS=(
    --override data.cache_in_ram=true
    --override data.num_workers=2
    --override paths.artifacts_root="${ARTIFACTS_ROOT}"
  )
  DE_EPOCHS_EDL=35
  DE_EPOCHS_SM=24
  EXTRA_PRED_ARGS=(--override paths.artifacts_root="${ARTIFACTS_ROOT}")
  N_BOOTSTRAP=2000
  SHIFT_EXTRA_ARGS=()
  BENCH_WARMUP=50
  BENCH_RUNS=200
  echo "==================================================================="
  echo "  SESSION 2C: FULL MODE (production output: ${ARTIFACTS_ROOT}/)"
  echo "  Deep Ensembles (35/24 ep) + Cross-Plane + Complete Eval (~3.5-4.5 h)"
  echo "==================================================================="
else
  echo "ERROR: MODE must be 'debug' or 'full', got '${MODE}'" >&2
  exit 1
fi

LOG_DIR="${ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

N_GPUS=$(python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.device_count())")
echo "Detected ${N_GPUS} CUDA GPU(s), DATA_ROOT=${DATA_ROOT}, BRATS_ROOT=${BRATS_ROOT:-<none>}"

run_de() {
  local gpu_id="$1"
  local cfg="$2"
  local ep="$3"
  local members="$4"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/04_train_deep_ensemble.py \
    --config "${cfg}" \
    --fixed-epochs "${ep}" \
    --members "${members}" \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "${EXTRA_TRAIN_ARGS[@]}"
}

run_cp() {
  local gpu_id="$1"
  local planes="$2"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python scripts/05_train_cross_plane.py \
    --config configs/session2_benchmark/cross_plane_edl.yaml \
    --planes "${planes}" \
    --data-root "${DATA_ROOT}" \
    --cpu-threads 2 \
    "${EXTRA_TRAIN_ARGS[@]}"
}

gpu0_worker() {
  set -euo pipefail
  echo "[GPU 0] Training deep_ens_edl_pvtv2 members 0,1,2 (${DE_EPOCHS_EDL} ep)..."
  run_de 0 configs/session2_benchmark/deep_ens_edl_pvtv2.yaml "${DE_EPOCHS_EDL}" "0,1,2"
  echo "[GPU 0] Training cross_plane_edl planes ax,co (6 models)..."
  run_cp 0 "ax,co"
  echo "[GPU 0] Queue complete!"
}

gpu1_worker() {
  set -euo pipefail
  local dev="${1:-1}"
  echo "[GPU ${dev}] Training deep_ens_edl_pvtv2 members 3,4 (${DE_EPOCHS_EDL} ep)..."
  run_de "${dev}" configs/session2_benchmark/deep_ens_edl_pvtv2.yaml "${DE_EPOCHS_EDL}" "3,4"
  echo "[GPU ${dev}] Training deep_ens_softmax_pvtv2 members 0..4 (${DE_EPOCHS_SM} ep)..."
  run_de "${dev}" configs/session2_benchmark/deep_ens_softmax_pvtv2.yaml "${DE_EPOCHS_SM}" "0,1,2,3,4"
  echo "[GPU ${dev}] Training cross_plane_edl plane sa (3 models)..."
  run_cp "${dev}" "sa"
  echo "[GPU ${dev}] Queue complete!"
}

last_status() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "starting"
    return
  fi
  local line
  line=$(grep -E '\| INFO|\[GPU|Queue complete|Exported' "$f" 2>/dev/null | tail -n 1 || true)
  if [[ -n "$line" ]]; then
    echo "$line"
  else
    tail -n 1 "$f" 2>/dev/null || echo "starting"
  fi
}

echo "=== [2C] Step 1/5: Training Deep Ensembles (10) & Cross-Plane (9) ==="
if [[ "${N_GPUS}" -ge 2 ]]; then
  gpu0_worker > "${LOG_DIR}/s2c_gpu0.log" 2>&1 &
  PID0=$!
  gpu1_worker 1 > "${LOG_DIR}/s2c_gpu1.log" 2>&1 &
  PID1=$!

  while kill -0 "${PID0}" 2>/dev/null || kill -0 "${PID1}" 2>/dev/null; do
    sleep 30
    echo "--- $(date -u '+%H:%M:%S UTC') Session 2C training heartbeat ---"
    echo "  GPU0: $(last_status "${LOG_DIR}/s2c_gpu0.log")"
    echo "  GPU1: $(last_status "${LOG_DIR}/s2c_gpu1.log")"
  done

  S0=0; wait "${PID0}" || S0=$?
  S1=0; wait "${PID1}" || S1=$?
  if [[ "${S0}" -ne 0 || "${S1}" -ne 0 ]]; then
    echo "ERROR: Session 2C training failed (GPU0=${S0}, GPU1=${S1}). Last 40 lines:" >&2
    echo "=== GPU0 LOG ===" >&2; tail -n 40 "${LOG_DIR}/s2c_gpu0.log" >&2 || true
    echo "=== GPU1 LOG ===" >&2; tail -n 40 "${LOG_DIR}/s2c_gpu1.log" >&2 || true
    exit 1
  fi
else
  gpu0_worker
  gpu1_worker 0
fi

echo "=== [2C] Step 2/5: Exporting Deep Ensemble test.npz predictions ==="
CUDA_VISIBLE_DEVICES=0 python scripts/07_predict_oof_and_test.py \
  --config configs/session2_benchmark/deep_ens_edl_pvtv2.yaml \
  --split test --data-root "${DATA_ROOT}" --cpu-threads 2 "${EXTRA_PRED_ARGS[@]}" &
EP0=$!
DEV_SM=$([[ "${N_GPUS}" -ge 2 ]] && echo 1 || echo 0)
CUDA_VISIBLE_DEVICES="${DEV_SM}" python scripts/07_predict_oof_and_test.py \
  --config configs/session2_benchmark/deep_ens_softmax_pvtv2.yaml \
  --split test --data-root "${DATA_ROOT}" --cpu-threads 2 "${EXTRA_PRED_ARGS[@]}" &
EP1=$!
E0=0; wait "${EP0}" || E0=$?
E1=0; wait "${EP1}" || E1=$?
if [[ "${E0}" -ne 0 || "${E1}" -ne 0 ]]; then
  echo "ERROR: Deep Ensemble test export failed (E0=${E0}, E1=${E1})" >&2
  exit 1
fi

echo "=== [2C] Step 3/5: Single-Pass Clean Test Suite (09_evaluate_test_suite.py) ==="
python scripts/09_evaluate_test_suite.py \
  --pred-dir "${ARTIFACTS_ROOT}/predictions" \
  --ts-json "${ARTIFACTS_ROOT}/oof_gate/temperature_scaling.json" \
  --out-dir "${ARTIFACTS_ROOT}/eval" \
  --n-bootstrap "${N_BOOTSTRAP}"

echo "=== [2C] Step 4/5: Realistic Shifts (TorchIO), no_tumor, Cross-Plane 3x3 & Optional BraTS ==="
BRATS_ARGS=()
if [[ -n "${BRATS_ROOT}" ]]; then
  BRATS_CSV="${BRATS_CSV:-${ARTIFACTS_ROOT}/eval_shifts/brats2021_eval.csv}"
  BRATS_ARGS=(--brats-root "${BRATS_ROOT}" --brats-csv "${BRATS_CSV}")
fi
CUDA_VISIBLE_DEVICES=0 python scripts/10_evaluate_shifts_external.py \
  --configs configs/session2_benchmark/full_edl_main.yaml \
            configs/session2_benchmark/baseline_softmax_pvtv2.yaml \
            configs/session2_benchmark/deep_ens_edl_pvtv2.yaml \
            configs/session2_benchmark/mc_dropout_pvtv2.yaml \
  --pred-dir "${ARTIFACTS_ROOT}/predictions" \
  --cross-plane-config configs/session2_benchmark/cross_plane_edl.yaml \
  --out-dir "${ARTIFACTS_ROOT}/eval_shifts" \
  --data-root "${DATA_ROOT}" \
  --override paths.artifacts_root="${ARTIFACTS_ROOT}" \
  --cleanup-temp-archives \
  --require-torchio \
  "${SHIFT_EXTRA_ARGS[@]}" \
  "${BRATS_ARGS[@]}"

echo "=== [2C] Step 5/5: Standardized GPU Compute & Latency Benchmark (11_benchmark_compute.py) ==="
CUDA_VISIBLE_DEVICES=0 python scripts/11_benchmark_compute.py \
  --configs configs/session2_benchmark/full_edl_main.yaml \
            configs/session2_benchmark/baseline_softmax_pvtv2.yaml \
            configs/session2_benchmark/edl_resnet34.yaml \
  --out "${ARTIFACTS_ROOT}/eval/compute_benchmark.json" \
  --n-warmup "${BENCH_WARMUP}" \
  --n-runs "${BENCH_RUNS}"

echo "==================================================================="
echo "  SESSION 2C (${MODE}) COMPLETE!"
echo "  Final evaluation JSONs: ${ARTIFACTS_ROOT}/eval & ${ARTIFACTS_ROOT}/eval_shifts"
echo "==================================================================="
