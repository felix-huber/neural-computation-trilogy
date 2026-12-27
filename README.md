# Neural Computation Trilogy

[Felix Huber](https://x.com/huberfelix)

The three papers study which distinctions between histories can affect future computation. The first tests for failures, the second characterizes exact changes of representation, and the third studies how networks learn to maintain state.

## Papers

| # | Directory | Title | Status | Verification |
|---|---|---|---|---|
| **1** | [`01-what-random-tests-miss/`](01-what-random-tests-miss/) | [*What Random Tests Miss: When Drift Corrections Help Random Inputs and Hurt Repeated Ones*](01-what-random-tests-miss/what-random-tests-miss.pdf) | **Frozen & verified** (`cs.LG`) | `36/36` `SHA256SUMS` OK · `REPRODUCE_SH_OK strict=1` · `REPEAT_REPLAY_OK` · `SEED233_CHECK_OK` |
| **2** | [`02-move-the-frame/`](02-move-the-frame/) | [*Move the Frame: Learning Exact Mutable Memory Through Canonical Address Transport*](02-move-the-frame/move-the-frame.pdf) | **Frozen & verified** (`5 pp.`, `cs.LG`) | `58/58` `SHA256SUMS` OK · `PAPER2_REPRODUCE_SH_OK strict=1` · `137` standalone pure-kernel Lean 4.37.1 theorems (`33` `#print axioms` certs, zero Mathlib, zero `sorry`) |
| **3** | `03-keep-the-state/` | *Keep the State* | Research in progress | — |

---

## Formal results

[Consequence.lean](Consequence.lean) contains the proofs shared across the three papers. The main results cover distinguishability by future observations, changes of reference frame, bounded transactional memory, reversible learning and the conditional value of memory.

The [verification record](proof-check.txt) lists the toolchain, scope and axiom dependencies. From a Lean 4.37.1 environment with Mathlib v4.37.1, run `lake env lean -j1 Consequence.lean` using the path to the file. The paper-specific certificates below have their own build instructions.

## Verification

### Paper 1 — What Random Tests Miss
```bash
cd 01-what-random-tests-miss
shasum -a 256 -c SHA256SUMS
```
See [`01-what-random-tests-miss/README.md`](01-what-random-tests-miss/README.md) for the full strict replay, paired-input replay, seed-233 Lean 4.37.1 certificate rebuild, and typesetting build commands.

### Paper 2 — Move the Frame
```bash
cd 02-move-the-frame
shasum -a 256 -c SHA256SUMS
./reproduce.sh --strict
```
See [`02-move-the-frame/README.md`](02-move-the-frame/README.md) for Lean 4.37.1 verification, `replay_core_tables.py`, `pdflatex` build instructions, and explicit scope & boundary disclosures.

---

## License

Licensed under the [MIT + No Capture License 1.1 (`MITNC-1.1`)](LICENSE) for eligible original text, figures, code, Lean proofs, benchmarks, and weights. Third-party material retains its own terms.
