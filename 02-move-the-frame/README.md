# Move the Frame

**Learning Exact Mutable Memory Through Canonical Address Transport**  
Felix Huber

[Read the paper](move-the-frame.pdf) · [Typesetting source](source/move-the-frame.tex) · [arXiv source archive](move-the-frame-arxiv.tar.gz) · [Strict replay log](strict.log) · [Metadata](metadata.txt)

A fixed physical address follows a mutable value through arbitrary permutations when the frame moves while stored payloads stay stationary. This clean-room release consolidates the Paper 2 manuscript, standalone pure-kernel Lean 4.37.1 certificates, and SHA-256-locked empirical receipts with explicit boundary disclosures.

## What is verified here

| Component | Contents | Verification |
|---|---|---|
| `lean/EditMonoid.lean` | 32 theorems (11 `#print axioms` certificates: associativity, Array Equivalence, causal footprint, zero-ghost diagonal expectation, Harvard consult invariance, 2-level nested savepoint/rollback, capacity overflow, key uniqueness, renaming equivariance) | Pure Lean 4.37.1 (zero Mathlib, `0` `sorry`, `0` `native_decide`) |
| `lean/Paper2CapacityAndOnlineCert.lean` | 89 theorems (14 `#print axioms` certificates: clamped-gate exactness, zero fractional support, linear live-universe memory bound, $2^{0.1887 d}$ exponential addressable keyspace, Rankin obtuse upper bound; internal gate helper sanitized to `clampedGateHit`) | Pure Lean 4.37.1 (zero Mathlib, `0` `sorry`, `0` `native_decide`) |
| `lean/int4_223b_binary_cert.lean` | 16 theorems (8 `#print axioms` certificates for the 223-byte INT4 binary runtime) | Pure Lean 4.37.1 (zero Mathlib, `0` `sorry`, `0` `native_decide`) |
| `receipts/*.json` | 6 Paper-2 continuous-key zero-retraining receipts + `final_int4_223b_binary_cert.json` | SHA-256 locked and numerically checked by `verify_paper2.py` |

An external Mathlib/Lake module (`SpinProofs/AttentionFrames.lean`, 14 theorems + 2 lemmas on real-matrix prefix-frame cancellation and Householder determinants) requires external Lake/Mathlib dependencies and is intentionally kept separate from the 137 standalone pure-kernel declarations bundled in `lean/`.

## Reproduce the verification

Requires Python 3.10+ and Lean 4.37.1 (`lean` on `PATH` or `~/.elan/bin/lean`).

```bash
shasum -a 256 -c SHA256SUMS
./reproduce.sh --strict
```

`./reproduce.sh --strict` rebuilds all three Lean 4.37.1 files from scratch, audits all 33 `#print axioms` lines for standard axioms only, executes live planted-fault rejections against all three Lean files and receipt assertions, checks every metric in all 7 receipts, and verifies zero forbidden strings or private host paths in all authored source, Lean, script, and documentation files.

## Build the paper

Compile the standalone single-file LaTeX source with `pdflatex` (TeX Live 2024+):

```bash
mkdir -p build
(cd source && pdflatex -halt-on-error -output-directory=../build move-the-frame.tex && pdflatex -halt-on-error -output-directory=../build move-the-frame.tex)
```

## Explicit scope & boundary notes

- **Live execution vs. archived receipt verification:** `./reproduce.sh --strict` live-rebuilds all 137 standalone pure-kernel Lean 4.37.1 theorems (`33` `#print axioms` certificates) plus `3/3` live Lean planted-fault rejections, and `replay_core_tables.py` live-executes the `EditMonoid` vs. `PlainIndexedArray` equivalence benchmark (`N = 16, 64` at `T = 1,024`). By contrast, the `223 B` INT4 C-runtime counts (`receipts/final_int4_223b_binary_cert.json`) and the 6 empirical neural-controller summaries (`receipts/paper2_*.json`) verify archived SHA-256-locked receipts rather than retraining or re-executing the C/neural suites from scratch; bit-exact state agreement alone does not claim a serial or parallel speed crossover.
- **Addressable keyspace vs. live payload capacity:** Error-correcting codebooks provide $2^{0.1887 d}$ addressable keys ($2^{115}$ in $\mathbb{R}^{512}$), while simultaneous live payload state scales linearly as $O(N_{\mathrm{live}} \cdot d)$ bytes.
- **Array Equivalence Theorem:** On hard discrete operations, monoid execution and plain indexed-array execution are bit-identical (`EditMonoid.array_equivalence`). Plain indexed arrays tie exactness and run $32\times\text{--}194\times$ faster with $9\times\text{--}51\times$ less memory on serial workloads.
- **Empirical front-end boundaries:** Trained controllers `s29`/`s43` fail $0/96$ on terminal literal `SET`, exhibit $28/24$ non-odd swaps in Level-6 decompilation, and `s43` fires `d_scope = 1.0` on raw `NOP` unless skipped (`876` vs `321`). No native GPU speed advantage over DeltaNet is claimed.
