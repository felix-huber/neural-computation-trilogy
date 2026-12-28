# The Science of Consequence

Felix Huber · Reader edition · 28 December 2026

These are the small checks included in the PDF attachments. Extract the entire archive and run from the directory containing this file. Keep assertions enabled. Use Python 3.11 or later with uv and Lean 4.37.1. The first run may download packages. All the examples run on CPU.

## I · What Random Tests Miss, §7

```sh
uv run --with 'numpy>=2' --with 'torch>=2.6' python -B 01-drift/shadow.py
uv run --with 'numpy>=2' --with 'torch>=2.6' python -B 01-drift/replay_word.py
```

The first command discovers auxiliary centers numerically and checks an integer certificate for the exact exported weights. It tests a 100,000-step projection interval. The second runs the word from §6 in binary32 and binary64. Failure times can vary across machines. The interval proof concerns exact real arithmetic.

## II · Move the Frame, §§5–7

```sh
python3 -B 02-frame/weak_edits.py
(cd 02-frame/paired && python3 -B certificate.py)
```

The first command compares the actual partitions of 5,648 histories under three parameter settings, including every map on the digit alphabet. It also checks the 573-bit width. The second independently checks the paired binary questionnaire and a planted error.

## III · Keep the State, §§1, 5 and 7–9

```sh
lean 03-state/OneDeletion.lean
lean 03-state/BitBudget.lean
lean 03-state/Thresholds.lean
uv run --with numpy --with torch python -B 03-state/one_delete.py
uv run --with numpy --with torch python -B 03-state/nonlinear/trace.py
uv run --with numpy --with torch python -B 03-state/LastChance8.py
python3 -B 03-state/interview.py
```

* §1. OneDeletion proves the rational transition identities and fixed-width bit bound for the clipped learner. The numerical test runs all 4,096 twelve-bit histories in three precisions.
* §5. BitBudget proves the fixed-width bound given a complete list of distinct joint responses.
* §7. The smooth learner reveals a sign through a derivative with respect to the target. Its 512-way score separation is numerical.
* §8. Thresholds proves that, for distinct positions listed by increasing threshold, equality of all deletion replies up to budget k is equivalent to equality of the first k positions. The response equals one plus the number of skipped ranks. The SGD reduction, counting formula and §9 query bounds have written proofs in the paper.
* §§8–9. LastChance8 uses PyTorch gradients on all 40,320 histories with all 37 masks of size at most two, both with and without the reset. Its last eight rows evaluate the formula. Separately, interview computes the response partitions for all budgets at eight positions and searches decision trees for two withdrawals at four through eight positions. Its fixed check compares the construction against every required pair of rival records with a common first position.

The larger reader archive includes selected data and evaluators. The 125M checkpoint behind Figure 1 of Paper III is unavailable. Recounting its saved results cannot verify fresh model behavior.

Felix Huber · MIT + No Capture 1.1
