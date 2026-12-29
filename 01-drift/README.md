# What Random Tests Miss

**Worst-Case Drift, Reversals and Certification in Recurrent Group Tracking**  
Felix Huber

[The last interview, p. 13](what-random-tests-miss.pdf#page=13) recovers the meanings of opaque writes from failed replies and tests both directions of cyclic misalignment. [Study and controls](../studies/LastInterview50/README.md)

[How far away is the first disagreement?, p. 12](what-random-tests-miss.pdf#page=12) identifies all nine pairs invisible through two edits. [Finite diagnostics](../studies/TwoSides50/README.md) · [Decision checks](../studies/Decision/README.md)

[Read the paper](what-random-tests-miss.pdf) · [LaTeX source](source/main.tex) · [Metadata](metadata.txt) · [Public repository](https://github.com/felix-huber/neural-computation-trilogy)

[Prefix reconstruction and edit witnesses, pp. 10–11](what-random-tests-miss.pdf#page=10) gives a complete intervention for identifying the last writer and a bound on the number of edits needed to expose an error. [Prefix reconstruction](../studies/LastWrite/rewind.py) and [the four-site enumeration](../studies/FutureChoice/order.py) are independent of the neural drift panel. The mathematical arguments in Appendix H have executable checks and are outside the earlier formal certificate.

[Which examples tell us where to look?, p. 10](what-random-tests-miss.pdf#page=10) asks which two test groups recover the complete set of balanced comparisons. The [finite checks](../studies/BitProof/README.md) separate balance from the minimum-distance screen and include a counterexample to transfer at modulus 18.

We tested a guarded correction, orthogonal projection and spectral normalization. With the guarded correction, 33 of 42 models maintained 95% accuracy longer on random inputs. In 12 of those 33, the earliest error across repeated moves came sooner. Three lost at least 10% of the original repeat horizon. In the transfer panel, six of 14 gains reversed and one lost at least 10%. Both repetition tests were retrospective. Orthogonal projection also gave 10 reversals among 22 development gains and two among five transfer gains. Spectral normalization gave no random gains. The 24-state certificate in Appendix B gives a separate example of a guarantee for every finite input when the state snaps to the nearest center at each step.

[Pages 8–9](what-random-tests-miss.pdf#page=8) use a separate finite arithmetic family. [Replay the probes and exact stop](../studies/cuts/README.md). The distance certificate uses enumeration and the parity and period arguments are checked in Lean.

## Reproduce the results

Run `python3 coverage.py` for the additional test of the seed-233 transition table. It enumerates periodic inputs, constructs a shortest covering word, checks single-entry changes and computes the exact mean coverage of a uniform random word. It also checks a minimum observation schedule for the printed walk. A final read misses 459 redirections and 459 exchanges. The same 24 reads catch every case. The disjoint witnesses certify the lower bound for each class.

[Can the checker share a mistake?, p. 6](what-random-tests-miss.pdf#page=6) checks every permutation of the three instruction labels at all 24 starts. The word `01` identifies the labeling from its endpoint when the decoder is independent and only the symbol assignment can be wrong. The 72-step tour covers a larger fault class with intermediate observations.

Run `uv run --no-project --with numpy --with torch python -B replay_word.py` here. It checks all 72 transitions in both precisions, then reads all 262,145 prefixes of each constant word and of 2 followed by 65,536 copies of 0211. It builds each generator's eight 4 by 4 real matrices from the normalized quaternion weights in the target dtype. The projected path uses the transition table computed from the checkpoint. All prefixes agree with the reference. The continuous endpoint is 7 instead of 22. First-error indices can change with floating-point evaluation order, so the script checks the failure, endpoint and controls without requiring a bit-identical crossing time.

[Figure 1](figure-1.png) uses the 42 paired records in `repeats/serial.jsonl`. [Figure 2](source/weakest-move.pdf) uses the six moves of the Spin model with seed 702 on A₄ × C₅ from `repeats/transfer.jsonl`. From the parent directory, run `uv run --with pymupdf python figures.py`. The reproduction archive retains the compiler diagnostics by filename. The release omits the temporary build directories and updates the checksums of the two affected JSON files.

The public trilogy release lives at [https://github.com/felix-huber/neural-computation-trilogy](https://github.com/felix-huber/neural-computation-trilogy). Use the source and companion files in this directory for offline reproduction.

Use a clean directory with uv, elan, a C11 compiler and Git. In this public repository, `coverage.py`, `replay_word.py`, and `(cd certificate && ./check.sh)` run self-contained offline. The extended `repeats/replay.sh` script additionally expects the separate `what-random-tests-miss/` companion project checkout alongside `repeats/`.

| Companion | Contents |
|---|---|
| [Paired inputs](repeats/) | Unpacked frozen model records, generator sweeps, transfer checks, and component tests in §§3–5 |
| [Seed 233](certificate/README.md) | Unpacked checkpoint, numerical box check, Lean sources, pinned dependencies and axiom audit |

```bash
shasum -a 256 -c SHA256SUMS
python3 -B coverage.py
uv run --no-project --with numpy --with torch python -B replay_word.py
(cd certificate && ./check.sh)
```

[Strict replay](strict.log) · [Paired replay](repeats.log) · [Certificate rebuild](certificate.log)

The strict and paired runs were executed on a Mac Studio. The seed-233 certificate has a separate build log.

The first command sequence verifies archived observations and recomputes selected results. It does not retrain all models. The separate seed-233 check verifies the checkpoint's box membership numerically, then checks the real-arithmetic theorem with Lean 4.37.1. The proof assumes nearest-center projection at every step. The 42 edited networks were evaluated empirically.

## Two post-training controls

For the independent edits in Section 3, after extraction, run the following from the release directory. Each fit uses the same tapes as its unedited control. This writes a fresh result under `replay/`. [Recorded measurements](controls/standard.json) include per-fit horizons, medians, paired bootstrap intervals and conditional Wilson intervals. [Normalization diagnostics](controls/control.json) explain the many ties.

```bash
(cd replay && uv run --no-project --with numpy --with torch python ../controls/standard.py)
(cd replay && uv run --no-project --with numpy python ../controls/diagnostics.py)
```

## Build the paper

Compile directly from `source/`:

```bash
(cd source && tectonic -X compile main.tex --outdir .)
```

## Reading small samples

[Wilson 95% lookup](intervals.csv) gives descriptive limits for the small-sample denominators used here. Look up successes and trials together. The table is a calculator, not additional data. Cases sharing a prefix, a program or fitted weights can be correlated. The limits do not establish precision across new training runs. Exact enumerations and proofs have no sampling uncertainty within their stated domain.

## License

Copyright © 2026 Felix Huber. The original paper, figures, prose, and trained weights are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). Original verification, diagnostic, and reproduction scripts and Lean proofs are separately licensed under the standard [MIT License](../LICENSE-CODE) (SPDX `MIT`). Third-party materials and dependencies remain under their respective terms.
