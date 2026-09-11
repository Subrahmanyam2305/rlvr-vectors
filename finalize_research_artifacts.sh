#!/usr/bin/env bash
# Reporting only: wait for every committed stage, then export completed results.
set -euo pipefail
cd /home/ubuntu/rlvr-vectors
set -a
source .env
set +a
export OMP_NUM_THREADS=2
while [[ ! -f outputs/teacher_trace_calibration/development_decision.json || ! -f outputs/transfer_calibration/summary_learned_control.json || ! -f outputs/transfer_calibration/gradient_precision/audit.json ]]; do sleep 30; done
if .venv/bin/python3 - <<'PY'
import json
from pathlib import Path
p = Path('outputs/teacher_trace_calibration/development_decision.json')
raise SystemExit(0 if json.loads(p.read_text())['passes_advance_rule'] else 1)
PY
then
  while [[ ! -f outputs/teacher_trace_calibration/confirmation/summary.json ]]; do sleep 30; done
fi
.venv/bin/python3 analyze_completed_research.py
.venv/bin/python3 summarize_followup_development.py
.venv/bin/python3 summarize_transfer_for_paper.py
.venv/bin/python3 plot_transfer_confirmation.py
.venv/bin/python3 export_completed_research.py
