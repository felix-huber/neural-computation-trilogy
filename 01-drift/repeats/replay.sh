#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
uv run --frozen --project ../what-random-tests-miss python cycles.py > cycles.new
uv run --frozen --project ../what-random-tests-miss python serial.py > serial.new
uv run --frozen --project ../what-random-tests-miss python subsets.py > subsets.new
uv run --frozen --project ../what-random-tests-miss python panels.py --fresh
uv run --frozen --project ../what-random-tests-miss python example.py
uv run --frozen --project ../what-random-tests-miss python transfer_repeats.py > transfer.new
uv run --frozen --project ../what-random-tests-miss python subsets.py --transfer > extra.new
uv run --frozen --project ../what-random-tests-miss python verify.py --fresh
for file in serial cycles subsets transfer extra; do
  suffix=jsonl
  if [ "$file" = cycles ]; then suffix=json; fi
  cmp "$file.new" "$file.$suffix"
done
echo "Transfer replay matched all 17 weight digests and 34 random T95 values. All five result files match."
for check in tapes periodic components crossover cycle_swap; do
  uv run --frozen --project ../what-random-tests-miss python "$check.py" > "$check.new"
  cmp "$check.new" "$check.txt"
  echo "$check matched"
done
uv run --frozen --project ../what-random-tests-miss python radius.py > radius.new
uv run --frozen --project ../what-random-tests-miss python check_interventions.py
echo REPEAT_REPLAY_OK
