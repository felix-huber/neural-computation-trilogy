#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
uv run --no-project --with 'numpy>=2' --with 'torch>=2.6' python check_weights.py
if [[ ! -d .lake/packages/mathlib ]]; then
    lake exe cache get
fi
lake build SpinProofs.RawWeightsEndToEndCert
lake env lean Audit.lean
echo SEED233_CHECK_OK
