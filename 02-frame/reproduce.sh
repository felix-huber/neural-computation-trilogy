#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

STRICT=0
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    --help|-h)
      echo "usage: ./reproduce.sh [--strict]"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -f SHA256SUMS ]]; then
  echo "=== STEP 1: SHA256SUMS integrity check ==="
  shasum -a 256 -c SHA256SUMS
elif [[ "$STRICT" -eq 1 ]]; then
  echo "missing SHA256SUMS under --strict" >&2
  exit 1
fi

echo "=== STEP 2: Pure-kernel Lean 4.37.1 rebuild, receipts & hygiene audit ==="
"$PYTHON_BIN" verify_paper2.py

echo "=== STEP 3: Receipt planted-fault fail-closed check ==="
if "$PYTHON_BIN" verify_paper2.py --skip-lean --test-planted-fault > /dev/null 2>&1; then
  echo "verify_paper2.py --test-planted-fault unexpectedly exited 0" >&2
  exit 1
fi

echo "=== STEP 4: Live core algorithmic table & scope replay ==="
"$PYTHON_BIN" replay_core_tables.py

echo "PAPER2_REPRODUCE_SH_OK strict=${STRICT}"
