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

# The original parent writes this only after all four model processes exit.
while [[ ! -f outputs/transfer_calibration/summary_fresh_test_vllm.json ]]; do
  sleep 30
done
echo 'MATH complete; auditing saved results and merged weights.'
.venv/bin/python3 audit_transfer_confirmation.py > outputs/transfer_calibration/confirmation_audit.log 2>&1
.venv/bin/python3 audit_calibration_numerics.py > outputs/transfer_calibration/calibration_numerics_audit.log 2>&1
echo 'MATH audits passed; starting frozen GSM8K replication.'
.venv/bin/python3 gsm8k_replication.py run
