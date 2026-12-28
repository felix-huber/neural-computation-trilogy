# Reproducing The Science of Consequence

The files here support specific claims in the three papers. For the new results, see [the PDF attachment guide](NEW.md) and run its commands from this directory. For the commands below, start one level up at the repository root with Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Keep assertions enabled. The numerical examples run on CPU. The first run may download packages.

```sh
uv run --with numpy --with scipy python -B reproduce/check.py
```

Append `I`, `II` or `III` to select one paper. This first check recomputes results from saved observations and checks the reported counts for the savepoint model. The experiments below separately exercise the algorithms. [Lean scope and commands](#lean-proofs) follow the experiments.

## Paper I

[What Random Tests Miss](01-drift/) asks how a gain on random inputs can hide a regression on one instruction.

```sh
python3 -B reproduce/01-drift/coverage.py
uv run --with 'numpy>=2' --with 'torch>=2.6' python -B reproduce/01-drift/replay_word.py
(cd reproduce/01-drift/fields && python3 -B audit.py)
```

* The [word replay](01-drift/replay_word.py) loads the seed-233 tensors. It checks all three constant inputs, the periodic witness and projection both after each update and every 100,000 steps. Floating-point failure times can depend on arithmetic.
* [Serial horizons](01-drift/serial.jsonl) cover 42 paired runs. The first line of the main check selects 19 improving on both aggregate measures. Of those, 16 lose at least 10% on an individual instruction and eight lose at least half. The six qualifying transfer runs come from [a separate panel](01-drift/transfer.jsonl). To regenerate the slower serial trajectories from the expanded matrices, run `uv run --with numpy --with torch python -B reproduce/01-drift/serial.py`.
* [Interview data](01-drift/interviews.npz) contain the key, packets and replies for 50 dictionaries. The extractor fits a matching from co-occurrence counts. Ground truth selects failed replies and separates correct from incorrect digits for diagnostic controls. Recovered dictionaries number 50, 50, 0 and 0 for failed replies, correct digits only, wrong digits only and shifted rows respectively.
* The [field audit](01-drift/fields/audit.py) checks 200 saved conditions against their keys. It does not rerun Qwen.

## Paper II

[Move the Frame](02-frame/) asks which positions still matter after a write is revised.

```sh
python3 -B reproduce/02-frame/restore_frame.py
python3 -B reproduce/02-frame/replay_core_tables.py
uv run --with numpy python -B reproduce/02-frame/data/ages.py
(cd reproduce/02-frame && python3 -B writes.py && python3 -B query.py 1048575=69)
python3 -B reproduce/02-frame/policies.py
(cd reproduce/02-frame/paired && python3 -B certificate.py)
(cd reproduce/02-frame/formulas && python3 -B demo.py && python3 -B certificate.py && uv run --with 'numpy>=2' python -B portable.py)
```

* [The codec](02-frame/codec.py) encodes the history of a million writes in [72 bytes](02-frame/million.bin) for four edits. The verifier checks 27 queries against forward replay and exhausts six smaller systems. The main check tests the leading coefficient in 84 parameter settings.
* [Five packets](02-frame/policies.py) separate all 16,384 write policies with known symbol meanings. The [paired verifier](02-frame/paired/certificate.py) checks a different interface, the 168-question adaptive strategy. It also rejects a planted error.
* The [formula tests](02-frame/formulas/) cover 68,112 programs and 272,448 planted single faults. The five-point mixed-precision check covers 340,560. The demonstration includes an outside-family failure.

## Paper III

[Keep the State](03-state/) asks what an implementation must retain to undo an operation or a lesson.

```sh
uv run --with numpy --with torch python -B reproduce/03-state/savepoint/check_operator.py
uv run --with numpy python -B reproduce/03-state/revision.py
uv run --with numpy python -B reproduce/03-state/grid/verify.py
uv run --with numpy python -B reproduce/03-state/nonlinear/successor.py
uv run --with numpy --with torch python -B reproduce/03-state/nonlinear/verify.py
uv run --with numpy --with torch python -B reproduce/03-state/nonlinear/trace.py
```

**Figure 1 has a reproduction limit.** The [saved aggregates](03-state/savepoints.json) identify the exact seed-101 checkpoint by digest. The main check recounts all four conditions, transplantation and nesting. [The evaluator](03-state/savepoint/scripts/eval_memory_regime_4interventions.py) comes from training revision `f7d0872` alongside the [model and evaluation dependencies](03-state/savepoint/scripts/run_stateformer_125m_6arm_h100.py) selected from that revision. The operator test clears saved planes on constructed tensors and checks live values and depths. **The 125M checkpoint is absent.** These checks cannot reproduce the model's predictions. The original evaluator also requires the GPT-2 tokenizer and WikiText-103 test split.

* [Route replay](03-state/revision.py) checks 50 edits and 50 restorations against saved outputs. [The grid test](03-state/grid/verify.py) distinguishes acquiring an incorrect assignment from copying an assignment incorrectly.
* The main check reconstructs [100 affine fits](03-state/lessons.npz) from terminal observations. It tests 409,400 withdrawals and measures the effect of rounding. It uses archived records as the reference.
* [Nonlinear replay](03-state/nonlinear/verify.py) regenerates synthetic data, trains the source with PyTorch autograd and compares a manual NumPy successor across 100,300 histories. [The successor](03-state/nonlinear/successor.py) alone reads only initial parameters and ten five-number records per panel. The payload is 400 bytes per panel, the same size as the raw training examples.
* [The trace experiment](03-state/nonlinear/trace.py) generates 512 sign strings for each of 50 initializations. It checks equality of the original parameter and momentum histories, reads one bit per silent step from target derivatives, then checks the result of withdrawing the first example. All targets stay fixed. Its nine-bit bound concerns this constructed family with public initialization and targets. Every final score is positive.

## Lean proofs

The new [rational learner](03-state/OneDeletion.lean), [shared profile bound](03-state/BitBudget.lean) and [threshold equivalence](03-state/Thresholds.lean) use only Lean's standard library. See [the short commands](NEW.md). The general query bounds in Paper III §9 have written proofs and a separate finite search. The 100,000-step projection and restricted editor results have written proofs with executable checks.

Install [elan](https://github.com/leanprover/elan). The proof builds use Lean 4.37.1. The first command may fetch the Mathlib cache.

```sh
(cd reproduce/01-drift/certificate && bash check.sh && lake env lean ../../Consequence.lean)
python3 -B reproduce/02-frame/verify_paper2.py
```

[Paper I](01-drift/certificate/README.md) includes a real-arithmetic theorem conditional on parameter bounds and a separate numerical bridge from the saved tensors. [Paper II](02-frame/lean/) covers the edit algebra and selected capacity and layout results. Its checker rebuilds three files, inspects axiom reports and tests three false statements. [Consequence.lean](Consequence.lean) covers continuation equivalence and selected learning, rollback and merge identities. The leading coefficient, paired scheduling argument and nonlinear experiments have separate mathematical or executable checks. The Lean files do not certify the empirical measurements.

[License](../LICENSE) · Felix Huber
