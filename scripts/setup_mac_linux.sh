#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests
if [[ ! -f results/smoke_first_run/metrics.json ]]; then
  python run_classical.py --mode fixed --re 20 --device cpu --smoke --output results/smoke_first_run
fi
