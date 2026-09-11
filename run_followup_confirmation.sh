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
followup_study=${1:?Specify base_target_transfer or teacher_trace_calibration}
case "$followup_study" in base_target_transfer|teacher_trace_calibration) ;; *) exit 2 ;; esac
while [[ ! -f "outputs/$followup_study/development_decision.json" ]]; do sleep 30; done
if .venv/bin/python3 followup_confirmation.py gate --study "$followup_study"; then
  :
else
  followup_gate_status=$?
  if [[ "$followup_gate_status" -eq 2 ]]; then
    echo 'Development rule failed; reserved test set remains unused.'
    exit 0
  fi
  exit "$followup_gate_status"
fi
# Keep model memory available to finish every already committed development fit.
while [[ ! -f outputs/teacher_trace_calibration/development_decision.json || ! -f outputs/transfer_calibration/summary_learned_control.json ]]; do sleep 30; done
.venv/bin/python3 followup_confirmation.py prepare --study "$followup_study"
for mode in baseline svd random math_basis; do
  if [[ -f "outputs/$followup_study/confirmation/$mode/result.json" ]]; then continue; fi
  while true; do
    followup_mem_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
    followup_gpu_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$followup_mem_kib" -ge 6291456 && "$followup_gpu_mib" -ge 5000 ]]; then break; fi
    sleep 30
  done
  .venv/bin/python3 followup_confirmation.py merge --study "$followup_study" --mode "$mode" > "outputs/$followup_study/confirmation/merge_$mode.log" 2>&1
  .venv/bin/python3 followup_confirmation.py evaluate --study "$followup_study" --mode "$mode" > "outputs/$followup_study/confirmation/evaluate_$mode.log" 2>&1
done
.venv/bin/python3 followup_confirmation.py analyze --study "$followup_study"
