# Paper III — Keep the State: What Must Survive Rollback, Machine Unlearning and Stateful Revision

[Paper III PDF (11 pages)](keep-the-state.pdf) · [LaTeX source](source/keep-the-state.tex) · [Metadata](metadata.txt) · [Public repository](https://github.com/felix-huber/neural-computation-trilogy)

## Summary of Results

| Section / Table | Pages | Key Result |
|---|---:|---|
| Figure 1 & §1 (Consequence equivalence, Table 1) | [pp. 1–2](keep-the-state.pdf#page=1) | Nested undo state bound $\sum_{j=0}^d m^{j+1}$; one-bit log-loss tradeoff; tag-vs-payload rollback (`(0,7) → (7,0)` across 12 cases). |
| §2 (Silent Lesson & support loss, Tables 2–3, Fig. 2) | [pp. 3–4](keep-the-state.pdf#page=3) | 64 ridge learners identical on all present queries → 64 distinct binary16 answers after one shared lesson (min gap `1/8,192`); weights-only rollback `0/256` vs full `(W,P)` restoration `241/256` (original) and `244/256` (fresh refit); recursive resampling loses outcomes in `59/64` true-population-gated runs vs `0/64` support-preserving. |
| §3 (Planner, selective undo & Horizon-$h$ policy, Table 4) | [pp. 4–5](keep-the-state.pdf#page=4) | Six-switch planner: `64/64` present winners vs `18/384` next-edit failures without interaction rules; undoing one overwritten field chosen later needs `4 → 6` old bits; degree-4 `(1, 2x_1x_2x_3x_4)` misses `32/512` worlds; exact rational DP gives two-step regret `3/16` (0b), `1/8` (1b), `0` (2b) across 273 encodings + 3-XOR non-Helly counterexample. |
| §4 (Sealed SCONE Tangrams $N=640$, Tables 5–6) | [pp. 5–7](keep-the-state.pdf#page=5) | Final-board exact match after five instructions (`EM_5`): trained 3-seed reversible-ledger ensemble over frozen `Qwen2.5-7B-Instruct` reaches **`70.63%`** (`452/640`) vs 3-shot full-context CoT (`3.44%`, `329/640` unparseable), zero-shot stepwise full self-history (`17.34%`), shared-trunk no-ledger ensemble (`E−`, `60.63%`, `+10.00 pp`, `p=6.15e-11`; `C_ind` `60.00%`), and last-op + latest-deletion memory (`D`, `66.72%`, `+3.91 pp`, `p=0.00223`; `44/85` vs `31/85` on non-latest reinsertions); rotating bindings drops `-13.91 pp` overall (`-48.63 pp` conditional on the `183` changed-primitive episodes, `p=6.38e-18`). |
| §5 (Autonomous 18M & GPU crossovers, Table 7) | [p. 7](keep-the-state.pdf#page=7) | 3-seed `18M`-parameter (`17,988,100` in seed 202, preset `15m`) autonomous model (`3/3` non-quote + `96/96` zero-shot depth-4 + `0/6,144` prose stack ops; `2/3` full pass including two-line quotes, seed 101 bias `2.668` vs `2.561`/`2.423`); consequence-gated GPU memoization (`0/12` vs `12/12` corruptions; `20.27×` weight-space FP16 CUDA-Graph vs `18.90×` native graph below `20×` native bar; `522/522` single-bit faults + `18/18` clean = `540/540` under Hamming(523,512) SECDED); fused Triton `Spin(4)` beats cuDNN GRU at `L=256/1,024` (`52.2×`/`101.7×` faster than `PaTH_H2`) and reaches `248.63×` vs `PaTH_H2` at `L=4,096` (where GRU is `1.1%` faster); `75,264/75,264` per-seed 1-FT recovery (`225,792/225,792` across 3 seeds). |
| §6 (Diagnostics & honest boundaries, Table 8) | [pp. 7–8](keep-the-state.pdf#page=7) | Discloses retired StateMemBench `Set B` lexical-wrapper pilot (`10/30`, `0/6` status), 3B zero-CoT oracle ceiling (`68.5%` error → `9/16`), excluded single-seed 125M pilot, and single-seed `0/16` delayed held-out arithmetic / internal value-swap. |

## Verification & Build

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify.py
# Rebuild PDF from source/:
(cd source && tectonic -X compile keep-the-state.tex --outdir ..)
```

- **Recomputed offline:** Exact rational Silent Lesson normal equations & binary16 gaps, Horizon-2 exact rational DP (`273` encodings) & 3-XOR counterexample, and SCONE Wilson 95% CIs & exact two-sided McNemar binomial $p$-values from aggregate counts.
- **Matched against archived aggregate receipts (`evidence/`):** SCONE paired bootstrap CIs & Table 6 subset counts, T1 3-seed autonomous control, T3 GPU memoization & Hamming(523,512) fault partition (`512` data + `10` parity + `18` clean = `540`), Table 7 Triton/GRU/PyTorch/PaTH latencies, T4/T5 receipts, and retired pilot archives verified by `verify.py` for provenance. Episode-level SCONE predictions are archived in the companion lab repository; rescoring raw outputs requires local gold labels.

## License

Copyright © 2026 Felix Huber. The original paper, figures, prose, and trained weights are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). Original verification, diagnostic, and reproduction scripts and Lean proofs are separately licensed under the standard [MIT License](../LICENSE-CODE) (SPDX `MIT`). Third-party materials and dependencies remain under their respective terms.
