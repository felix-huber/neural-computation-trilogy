# Neural Computation Trilogy

**Author:** Felix Huber ([https://x.com/huberfelix](https://x.com/huberfelix))

Three companion papers on why learned recurrent computation drifts, how mutable computation can stay exact, and whether language models can learn to use exact mutable state:

1. **What Random Tests Miss** discovers why neural computation fails.
2. **Move the Frame** establishes how mutable computation can remain exact.
3. **Keep the State** asks whether language models can learn to use it.

This repository contains **only** clean, audited release bundles (manuscripts, Lean 4.37.1 certificates, reproduction archives, and verified logs). Raw lab scratchpads and work-in-progress experiments live in separate private archives.

---

## Papers & Release Status

| # | Directory | Title | Status | Verification |
|---|---|---|---|---|
| **1** | [`01-what-random-tests-miss/`](01-what-random-tests-miss/) | [*What Random Tests Miss: When Drift Corrections Help Random Inputs and Hurt Repeated Ones*](01-what-random-tests-miss/what-random-tests-miss.pdf) | **Frozen & verified** (`15 pp.`, `cs.LG`) | `29/29` `SHA256SUMS` OK · `REPRODUCE_SH_OK strict=1` · `REPEAT_REPLAY_OK` · `SEED233_CHECK_OK` |
| **2** | [`02-move-the-frame/`](02-move-the-frame/) | [*Move the Frame: Learning Exact Mutable Memory Through Canonical Address Transport*](02-move-the-frame/move-the-frame.pdf) | **Frozen & verified** (`5 pp.`, `cs.LG`) | `19/19` `SHA256SUMS` OK · `PAPER2_REPRODUCE_SH_OK strict=1` · `137` standalone pure-kernel Lean 4.37.1 theorems (`33` `#print axioms` certs, zero Mathlib, zero `sorry`) |
| **3** | `03-keep-the-state/` | *Keep the State* | **In progress** (added after locked local & crossover gates close) | — |

---

## Quick Verification

### Paper 1 — What Random Tests Miss
```bash
cd 01-what-random-tests-miss
shasum -a 256 -c SHA256SUMS
```
See [`01-what-random-tests-miss/README.md`](01-what-random-tests-miss/README.md) for the full strict replay, paired-input replay, seed-233 Lean 4.37.1 certificate rebuild, and `pdflatex` build commands.

### Paper 2 — Move the Frame
```bash
cd 02-move-the-frame
shasum -a 256 -c SHA256SUMS
./reproduce.sh --strict
```
See [`02-move-the-frame/README.md`](02-move-the-frame/README.md) for Lean 4.37.1 verification, `replay_core_tables.py`, `pdflatex` build instructions, and explicit scope & boundary disclosures.

---

## Licensing

As noted in [`01-what-random-tests-miss/README.md`](01-what-random-tests-miss/README.md), the trilogy plans to use [MIT + No Capture 1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) for eligible original text, figures, code, Lean proofs, benchmarks, and weights. Third-party material retains its own terms. This summary describes the licensing plan and grants no license by itself until a top-level `LICENSE` file is added.
