#!/usr/bin/env bash
# =============================================================================
# Vast.ai GPU Session 1: KL Weight & Annealing Sweep + TBraTS-2D + OOF CV Gate
# Strictly evaluates OOF validation predictions only; clean test split is NEVER
# touched in Session 1 (R8, R9, R12, R19).
# Supports full auto-resume per fold (.done markers).
# =============================================================================
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/brisc2025_full}"

echo "=== [Session 1] Verifying PyTorch & CUDA environment (Blackwell sm_120 requires PyTorch >= 2.7 + CUDA 12.8) ==="
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; x=torch.randn(2,3,256,256,device='cuda'); print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'OK:', x.mean().item())"

S1_CONFIGS=(
  "configs/session1_kl_sweep/edl_kl_002.yaml"
  "configs/session1_kl_sweep/edl_kl_010.yaml"
  "configs/session1_kl_sweep/edl_tbrats_kl_020.yaml"
  "configs/session1_kl_sweep/edl_kl_100.yaml"
  "configs/session1_kl_sweep/edl_anneal_1.yaml"
  "configs/session1_kl_sweep/edl_anneal_25.yaml"
  "configs/session2_benchmark/baseline_softmax_pvtv2.yaml"
)

# Optional DEviS+CUP: set RUN_DEVIS_CUP=1 to include
if [[ "${RUN_DEVIS_CUP:-0}" == "1" ]]; then
  S1_CONFIGS+=("configs/session1_kl_sweep/edl_devis_cup_opt.yaml")
fi

for cfg in "${S1_CONFIGS[@]}"; do
  echo "=== [Session 1] Training 5-fold CV: ${cfg} ==="
  python scripts/03_train_cv.py --config "${cfg}" --data-root "${DATA_ROOT}"
  echo "=== [Session 1] Exporting OOF predictions ONLY: ${cfg} ==="
  python scripts/07_predict_oof_and_test.py --config "${cfg}" --split oof
done

echo "=== [Session 1] Running OOF CV Protocol Selection Gate (NO TEST ACCESS) ==="
python scripts/08_select_oof_protocol.py \
  --oof-dir artifacts/predictions \
  --runs-dir artifacts/runs \
  --out-dir artifacts/oof_gate

echo "=== [Session 1 COMPLETE] Review artifacts/oof_gate/decision.json before starting Session 2! ==="
cat artifacts/oof_gate/decision.json
