# Paper III — Keep the State: What Must Survive Rollback, Machine Unlearning and Stateful Revision

[Paper III PDF (12 pages)](keep-the-state.pdf) · [LaTeX source](source/keep-the-state.tex) · [Metadata](metadata.txt) · [Public repository](https://github.com/felix-huber/neural-computation-trilogy)

## Summary of Results

| Section / Table | Pages | Key Result |
|---|---:|---|
| Figure 1 & §1 (Consequence equivalence, Table 1) | [pp. 1–2](keep-the-state.pdf#page=1) | Nested undo state bound $\sum_{j=0}^d m^{j+1}$; one-bit log-loss tradeoff; tag-vs-payload rollback (`(0,7) → (7,0)` across 12 cases). |
| §2 (Silent Lesson & support loss, Tables 2–3, Fig. 2) | [pp. 3–4](keep-the-state.pdf#page=3) | 64 ridge learners identical on all present queries → 64 distinct binary16 answers after one shared lesson (min gap `1/8,192`); weights-only rollback `0/256` vs full `(W,P)` restoration `241/256` (original) and `244/256` (fresh refit); recursive resampling loses outcomes in `59/64` true-population-gated runs vs `0/64` support-preserving. |
| §3 (Planner, selective undo & Horizon-$h$ policy, Table 4) | [pp. 4–5](keep-the-state.pdf#page=4) | Six-switch planner: `64/64` present winners vs `18/384` next-edit failures without interaction rules; undoing one overwritten field chosen later needs `4 → 6` old bits; degree-4 `(1, 2x_1x_2x_3x_4)` misses `32/512` worlds; exact rational DP gives two-step regret `3/16` (0b), `1/8` (1b), `0` (2b) across 273 encodings + 3-XOR non-Helly counterexample. |
| §4 (Sealed SCONE Tangrams $N=640$, Tables 5–6) | [pp. 5–7](keep-the-state.pdf#page=5) | Final-board exact match after five instructions (`EM_5`): trained 3-seed reversible-ledger ensemble over frozen `Qwen2.5-7B-Instruct` reaches **`70.63%`** (`452/640`) vs 3-shot full-context CoT (`3.44%`, `329/640` unparseable), zero-shot stepwise full self-history (`17.34%`), shared-trunk no-ledger ensemble (`E−`, `60.63%`, `+10.00 pp`, `p=6.15e-11`; `C_ind` `60.00%`), and last-op + latest-deletion memory (`D`, `66.72%`, `+3.91 pp`, `p=0.00223`; `44/85` vs `31/85` on non-latest reinsertions); rotating bindings drops `-13.91 pp` overall (`-48.63 pp` conditional on the `183` changed-primitive episodes, `p=6.38e-18`). |
| §5 (Shipped 3.6M & 18M causal interventions + GPU crossovers, Tables 7–8) | [pp. 7–8](keep-the-state.pdf#page=7) | **Shipped 3-seed `3.6M` real GPT-2 BPE checkpoints** (`4.10 MB` each in `weights/`, CPU replay via `savepoint_replay.py`): **`48/48`** `normal`, **`48/48`** matched `normal_chunked` (`max_diff <= 3.24e-5`), **`48/0/48/48/0`** `corrupt_saved_frames_only`, **`0/48`** Complete & Rollback on `permute`/`clear`, **`48/48`** `swap_S0_only` donor transplant, and **`48/48`** two-level nested `release -> rollback` + delayed post-release filler (`> w=16`, `rel_ready=True`, `p_rel ∈ [0.937, 1.000]`) at both `flen=32 > w=16` and post-freeze `flen=64 > w=16`, plus `0/6,144` WikiText-103 prose stack ops (`99.56–100.0%` tx write skip); identical `48/48` vs `0/48` pattern on archived 3-seed `18M` (`w=64`, `flen=93`); `20.27×` CUDA-Graph consequence-gated memoization (`0/12` vs `12/12` corruptions; `18.90×` native below `20×` bar; `540/540` Hamming(523,512) SECDED); fused Triton `Spin(4)` beating cuDNN GRU at `L=256/1,024` (`248.63×` vs `PaTH_H2` at `L=4,096`, `225,792/225,792` 1-FT recovery). |
| §6 (Diagnostics & honest boundaries, Table 9) | [pp. 8–9](keep-the-state.pdf#page=8) | Discloses retired StateMemBench `Set B` lexical-wrapper pilot (`10/30`, `0/6` status), 3B zero-CoT oracle ceiling (`68.5%` error → `9/16`), excluded single-seed 125M pilot, and single-seed `0/16` delayed held-out arithmetic / internal value-swap. |

## Verification & Build

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify.py
# Live CPU causal replay of all 3 shipped real GPT-2 BPE checkpoints (torch + stdlib only, zero downloads):
uv run --with torch python3 savepoint_replay.py --all-seeds --assert-pass
# Rebuild PDF from source/:
(cd source && tectonic -X compile keep-the-state.tex --outdir ..)
```

- **Recomputed offline:** Exact rational Silent Lesson normal equations & binary16 gaps, Horizon-2 exact rational DP (`273` encodings) & 3-XOR counterexample, and SCONE Wilson 95% CIs & exact two-sided McNemar binomial $p$-values from aggregate counts.
- **Matched against archived aggregate receipts (`evidence/`):** SCONE paired bootstrap CIs & Table 6 subset counts, T1 3-seed autonomous control, T3 GPU memoization & Hamming(523,512) fault partition (`512` data + `10` parity + `18` clean = `540`), Table 8 Triton/GRU/PyTorch/PaTH latencies, T4/T5 receipts, and retired pilot archives verified by `verify.py` for provenance. Episode-level SCONE predictions are archived in the companion lab repository; rescoring raw outputs requires local gold labels.
- **Repeated-operation stress boundary (native PyTorch on shipped 3.6M checkpoints):** Under an adversarial post-hoc repetition stress test inserting 16 and 32 consecutive empty `savepoint` / `release` cycles before the filler (keeping max depth at 2), seeds `101` and `202` preserve the outer savepoint `16/16` through 32 cycles (`32/32`), whereas seed `303` emits a `1.85%` `release` leak during `savepoint` (`p_push = 0.9815`, `p_rel = 0.0185`) that passes single-step and nested checks (`16/16`) yet compounds geometrically under repetition (`14/16` at 16 cycles, `0/16` at 32 cycles; echoing Paper I's repetition-drift mechanism inside a soft transactional gate).

## License

Copyright © 2026 Felix Huber. The original paper, figures, prose, and trained weights are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). Original verification, diagnostic, and reproduction scripts and Lean proofs are separately licensed under the standard [MIT License](../LICENSE-CODE) (SPDX `MIT`). Third-party materials and dependencies remain under their respective terms.
