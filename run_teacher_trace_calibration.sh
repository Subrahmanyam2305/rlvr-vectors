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
mkdir -p outputs/teacher_trace_calibration
.venv/bin/python3 teacher_trace_calibration.py prepare
while [[ ! -f outputs/transfer_calibration/math_basis_numerics_audit.json || ! -f outputs/detector_transfer/hf_adapter_generation_probe.json ]]; do sleep 30; done
while true; do
  trace_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  trace_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [[ "$trace_mem_kib" -ge 3670016 && "$trace_gpu_mib" -ge 5000 ]]; then break; fi
  sleep 30
done
.venv/bin/python3 teacher_trace_calibration.py teacher > outputs/teacher_trace_calibration/teacher_generation.log 2>&1
.venv/bin/python3 teacher_trace_calibration.py curate > outputs/teacher_trace_calibration/curation.log 2>&1
if ! .venv/bin/python3 teacher_trace_calibration.py eligible; then
  echo 'Final method stopped at the predeclared teacher-data gate; fresh reserve untouched.'
  exit 0
fi
for mode in svd random math_basis; do
  while true; do
    trace_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    trace_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$trace_mem_kib" -ge 4194304 && "$trace_gpu_mib" -ge 14000 ]]; then break; fi
    sleep 30
  done
  if ! .venv/bin/python3 teacher_trace_calibration.py train --mode "$mode" > "outputs/teacher_trace_calibration/train_${mode}.log" 2>&1; then
    if rg -q 'CUDA out of memory|OutOfMemoryError' "outputs/teacher_trace_calibration/train_${mode}.log"; then
      while [[ ! -f outputs/transfer_calibration/summary_learned_control.json ]]; do sleep 30; done
      .venv/bin/python3 teacher_trace_calibration.py train --mode "$mode" > "outputs/teacher_trace_calibration/train_${mode}_retry.log" 2>&1
    else
      exit 1
    fi
  fi
done
.venv/bin/python3 teacher_trace_calibration.py lock
for mode in svd random math_basis; do
  .venv/bin/python3 teacher_trace_calibration.py merge --mode "$mode" > "outputs/teacher_trace_calibration/merge_${mode}.log" 2>&1
  .venv/bin/python3 teacher_trace_calibration.py evaluate --mode "$mode" > "outputs/teacher_trace_calibration/development_${mode}.log" 2>&1
done
.venv/bin/python3 teacher_trace_calibration.py analyze
