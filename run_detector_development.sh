#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/rlvr-vectors
set -a
source .env
set +a
export PATH="$PWD/.venv/bin:$PATH"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p outputs/detector_transfer
.venv/bin/python3 detector_transfer.py prepare
.venv/bin/python3 detector_transfer.py rms > outputs/detector_transfer/rms.log 2>&1
for mode in svd random math_basis; do
  if ! .venv/bin/python3 detector_transfer.py train --mode "$mode" > "outputs/detector_transfer/train_${mode}.log" 2>&1; then
    if rg -q 'CUDA out of memory|OutOfMemoryError' "outputs/detector_transfer/train_${mode}.log"; then
      while [[ ! -f outputs/transfer_calibration/summary_learned_control.json ]]; do sleep 30; done
      .venv/bin/python3 detector_transfer.py train --mode "$mode" > "outputs/detector_transfer/train_${mode}_retry.log" 2>&1
    else
      exit 1
    fi
  fi
done
for mode in svd random math_basis; do
  .venv/bin/python3 detector_transfer.py merge --mode "$mode" > "outputs/detector_transfer/merge_${mode}.log" 2>&1
  .venv/bin/python3 detector_transfer.py evaluate --mode "$mode" > "outputs/detector_transfer/development_${mode}.log" 2>&1
done
.venv/bin/python3 detector_transfer.py analyze
