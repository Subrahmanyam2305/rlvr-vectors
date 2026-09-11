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

while [[ ! -f outputs/transfer_calibration/math_basis_extraction_audit.json ]]; do
  sleep 30
done
while [[ ! -f outputs/transfer_calibration/calibration_numerics_audit.json ]]; do
  sleep 30
done

# Fit beside the three established inference workers only when headroom permits.
# Otherwise wait for the original replication to finish. No outcomes are read.
while [[ ! -f outputs/transfer_calibration/summary_two_benchmark.json ]]; do
  control_gpu_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  control_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  if [[ -s outputs/transfer_calibration/gsm8k_baseline_vllm/items.jsonl &&
        -s outputs/transfer_calibration/gsm8k_svd_vllm/items.jsonl &&
        -s outputs/transfer_calibration/gsm8k_random_vllm/items.jsonl &&
        "$control_gpu_free" -ge 9000 && "$control_mem_kib" -ge 3145728 ]]; then
    break
  fi
  sleep 30
done

echo 'Fitting the fixed learned mathematical-basis control.'
if ! .venv/bin/python3 learned_basis_control.py train > outputs/transfer_calibration/math_basis_fit.log 2>&1; then
  if rg -q 'CUDA out of memory|OutOfMemoryError' outputs/transfer_calibration/math_basis_fit.log; then
    echo 'Concurrent fit exhausted memory; retrying the unchanged fit after the original study finishes.'
    while [[ ! -f outputs/transfer_calibration/summary_two_benchmark.json ]]; do
      sleep 30
    done
    .venv/bin/python3 learned_basis_control.py train > outputs/transfer_calibration/math_basis_fit_retry.log 2>&1
  else
    exit 1
  fi
fi
.venv/bin/python3 learned_basis_control.py lock > outputs/transfer_calibration/math_basis_lock.log 2>&1
echo 'Control coefficients and execution configuration are fixed; original completed outcomes may now be inspected.'

while [[ ! -f outputs/transfer_calibration/summary_two_benchmark.json ]]; do
  sleep 30
done
.venv/bin/python3 learned_basis_control.py merge > outputs/transfer_calibration/math_basis_numerics.log 2>&1
.venv/bin/python3 learned_basis_control.py run
