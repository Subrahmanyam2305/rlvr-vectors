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
mkdir -p outputs/base_target_transfer
.venv/bin/python3 base_target_transfer.py prepare
while [[ ! -f outputs/detector_transfer/development_decision.json ]]; do sleep 30; done
for mode in baseline svd random math_basis; do
  .venv/bin/python3 base_target_transfer.py merge --mode "$mode" > "outputs/base_target_transfer/merge_${mode}.log" 2>&1
  .venv/bin/python3 base_target_transfer.py evaluate --mode "$mode" > "outputs/base_target_transfer/development_${mode}.log" 2>&1
done
.venv/bin/python3 base_target_transfer.py analyze
