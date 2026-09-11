#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/rlvr-vectors
set -a
source .env
set +a
export OMP_NUM_THREADS=2
export HF_HUB_DISABLE_PROGRESS_BARS=1
.venv/bin/python3 audit_gradient_precision.py plan
while [[ ! -f outputs/teacher_trace_calibration/development_decision.json || ! -f outputs/transfer_calibration/summary_learned_control.json ]]; do sleep 30; done
while true; do
  precision_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  precision_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [[ "$precision_mem_kib" -ge 4718592 && "$precision_gpu_mib" -ge 18000 ]]; then break; fi
  sleep 30
done
.venv/bin/python3 audit_gradient_precision.py run > outputs/transfer_calibration/gradient_precision/execution.log 2>&1
