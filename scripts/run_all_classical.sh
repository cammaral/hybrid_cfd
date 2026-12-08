#!/usr/bin/env bash
# Staged parametric campaign; export/validation gates must pass before screening.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:=.venv/bin/python}"
: "${DEVICE:=auto}"
: "${STEPS:=2500}"
: "${RUN_CFD:=1}"
: "${GROUP:=data}"
: "${RE_LIST:=10 12 15 20 22 25 30 32 35 38 40 45 48 50}"
"$PYTHON" -m pytest -q
if [[ "$RUN_CFD" == "1" ]]; then
  "$PYTHON" run_cfd.py --re $RE_LIST
fi
"$PYTHON" run_cfd.py --config configs/campaigns/cfd_audit.yaml
"$PYTHON" run_export.py --re $RE_LIST
"$PYTHON" run_export.py --check-only --re $RE_LIST
"$PYTHON" run_classical.py --config configs/campaigns/pinn.yaml --group "$GROUP" --steps "$STEPS" --device "$DEVICE" --seeds 42 --resume
"$PYTHON" run_classical_summary.py
"$PYTHON" run_classical_plot.py
