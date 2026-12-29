# The Science of Consequence

*Three papers on reliable neural computation* · Felix Huber · 29 December 2026

> The past is everything that happened. State is everything that can still make a difference.

| Read | Subtitle | Pages | Verification (MIT) |
|---|---|---:|---|
| [Prologue](00-prologue.pdf) | Continuation equivalence across all three papers | 1 | [prologue.tex](prologue.tex) |
| [I · What Random Tests Miss](01-what-random-tests-miss.pdf) | Worst-Case Drift, Reversals and Certification in Recurrent Group Tracking | 16 | [01-drift/](01-drift/README.md) · `coverage.py` · `certificate/` |
| [II · Move the Frame](02-move-the-frame.pdf) | Householder Reflection Limits, Savepoint Transport and Exact Revision State | 15 | [02-frame/](02-frame/README.md) · `verify_paper2.py` · `lean/` |
| [III · Keep the State](03-keep-the-state.pdf) | What Must Survive Rollback, Machine Unlearning and Stateful Revision | 11 | [03-state/](03-state/README.md) · `verify.py` · `evidence/` |
| [Combined Volume](the-science-of-consequence.pdf) | Complete 43-page book with cross-linked bookmarks | 43 | [collect.py](collect.py) |

## Highlights & Drop-In Diagnostics

- **Paper I (Detection):** Among 42 development and 17 transfer recurrent group-tracking networks (`DeltaProduct`, `PaTH`, `Spin`, `Householder`), post-training drift correction raised median random-input horizon ratio to `2.42` while leaving earliest constant-repeat ratio at `1.00`; `12/33` development and `6/14` transfer random gains failed earlier on repeats. Includes Lean-certified per-step nearest-center projection on `S_4` (seed 233) and the **Three-Check Post-Edit RNN Audit**.
- **Paper II (Invariance):** Proves the single-reflection ceiling ($N \le d+1$) and introduces the **Disjoint-Swap Reflection Stress Test** (`0/4` across tested $m \in \{2, 16, 128, 1{,}024, 8{,}192\}$ vs. `4/4` endpoint routing; `500/500` vs. `54/500` on Gaussian keys), savepoint frame transport (`6,336/9,216` fail in-place vs. `0/9,216` with transport), and exact point-revision state complexity (`(q-1)k \log_2 n` bits; `573` bits for 4 edits on $2^{20}$ writes).
- **Paper III (Construction):** Formalizes continuation equivalence across online-learning rollback (**Silent Lesson**: 64 present-identical ridge learners produce 64 distinct binary16 answers after one lesson; `0/256` weights-only vs. `241/256` & `244/256` with inverse precision), horizon-$h$ optimal policies (exact two-step regret `3/16 → 1/8 → 0` + 3-XOR non-Helly counterexample), sealed SCONE Tangrams ($N=640$: `70.63%` reversible ledger vs. `60.63%` no-ledger `E−`, $p=6.15\times 10^{-11}$, and `66.72%` last-op + latest-deletion `D`, $p=0.00223$; `-13.91 pp` / `-48.63 pp` under binding rotation), 3-seed 18M autonomous control, consequence-gated GPU memoization (`20.27×` CUDA-Graph), and fused Triton `Spin(4)` scans.

## Offline Verification

All checks run offline from the repository root with Python 3.11+ (no network or training required):

```bash
(cd 01-drift && python3 -B coverage.py)
(cd 02-frame && python3 -B verify_paper2.py)
(cd 03-state && python3 -B verify.py)
python3 -B min_consequence.py
```

## Licensing

- **Manuscripts, PDFs, figures, prose, documentation, and original trained weights:** [MIT + No Capture License 1.1](LICENSE) (`LicenseRef-MITNC-1.1`).
- **Original verification, diagnostic, and reproduction scripts and Lean proofs:** standard [MIT License](LICENSE-CODE) (`SPDX-License-Identifier: MIT`), so any academic or industry group can run and adopt the diagnostic tests without friction.
- Third-party libraries, datasets, and upstream weights remain under their respective upstream licenses.
