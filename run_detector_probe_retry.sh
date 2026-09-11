#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/rlvr-vectors
set -a
source .env
set +a
export OMP_NUM_THREADS=2
export HF_HUB_DISABLE_PROGRESS_BARS=1
while true; do
  probe_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  probe_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [[ -f outputs/transfer_calibration/math_basis_numerics_audit.json && "$probe_mem_kib" -ge 4718592 && "$probe_gpu_mib" -ge 6000 ]]; then break; fi
  sleep 30
done
if ! .venv/bin/python3 probe_detector_generation.py > outputs/detector_transfer/hf_adapter_probe_retry.log 2>&1; then
  while [[ ! -f outputs/transfer_calibration/summary_learned_control.json ]]; do sleep 30; done
  .venv/bin/python3 probe_detector_generation.py > outputs/detector_transfer/hf_adapter_probe_final_retry.log 2>&1
fi
