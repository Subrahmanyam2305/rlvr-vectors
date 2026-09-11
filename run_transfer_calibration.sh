#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/rlvr-vectors
set -a
source .env
set +a
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python3 transfer_calibration.py prepare
.venv/bin/python3 transfer_calibration.py evaluate --mode baseline --split val
.venv/bin/python3 transfer_calibration.py train --mode svd
.venv/bin/python3 transfer_calibration.py train --mode random
.venv/bin/python3 transfer_calibration.py evaluate --mode svd --split val
.venv/bin/python3 transfer_calibration.py evaluate --mode random --split val
.venv/bin/python3 transfer_calibration.py evaluate --mode fixed --split val
