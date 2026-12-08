#!/usr/bin/env python3
"""Backward-compatible entrypoint for the consolidated classical pipeline.

The uploaded stage1 implementation relied on incompatible modules and is
archived at legacy_stage1/run_pinn_from_uploaded_update.py. Use:
  python run_pinn.py --mode fixed --re 20 --smoke --device cpu
or
  python run_classical.py --mode fixed --re 20 --smoke --device cpu
"""
from run_classical import main
if __name__ == '__main__':
    main()
