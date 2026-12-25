# What Random Tests Miss

**When Drift Corrections Help Random Inputs and Hurt Repeated Ones**  
Felix Huber

[Read the paper](what-random-tests-miss.pdf) · [Typesetting source](what-random-tests-miss-arxiv.tar.gz) · [Metadata](metadata.txt)

We tested a guarded correction, orthogonal projection and spectral normalization. With the guarded correction, 33 of 42 models maintained 95% accuracy longer on random inputs. In 12 of those 33, the earliest error across repeated moves came sooner. Orthogonal projection also gave 10 reversals among 22 development gains and two among five transfer gains. Spectral normalization gave no random gains. The 24-state certificate in §14 gives a separate example of a guarantee for every finite input when the state snaps to the nearest center at each step.

## Reproduce the results

The [trilogy documents repository](https://github.com/felix-huber/neural-computation-trilogy) is private. Use the archives in this directory for reproduction.

Use a clean directory with uv, elan, a C11 compiler and Git. The three companions cover different questions.

| Archive | Contents |
|---|---|
| [Original experiments](what-random-tests-miss-reproduce.tar.gz) | Stored measurements, deployment checks, Lean checks and fault tests |
| [Paired inputs](what-random-tests-miss-repeats.tar.gz) | Frozen model arrays, generator sweeps, transfer checks, the four-state example and the six checks in §§12–13 |
| [Seed 233](what-random-tests-miss-certificate.tar.gz) | Checkpoint, numerical box check, Lean sources, pinned dependencies and axiom audit |

```bash
shasum -a 256 -c SHA256SUMS
mkdir replay
tar -xzf what-random-tests-miss-reproduce.tar.gz -C replay
tar -xzf what-random-tests-miss-repeats.tar.gz -C replay
tar -xzf what-random-tests-miss-certificate.tar.gz -C replay
(cd replay/what-random-tests-miss && ./reproduce.sh --strict)
(cd replay && ./repeats/replay.sh)
(cd replay/certificate && ./check.sh)
```

[Strict replay](strict.log) · [Paired replay](repeats.log) · [Certificate rebuild](certificate.log)

The strict and paired runs were executed on a Mac Studio. The seed-233 certificate has a separate build log.

The first command sequence verifies archived observations and recomputes selected results. It does not retrain all models. The separate seed-233 check verifies the checkpoint's box membership numerically, then checks the real-arithmetic theorem with Lean 4.37.1. The proof assumes nearest-center projection at every step. The 42 edited networks were evaluated empirically.

## Two post-training controls

For Section 15, after extraction, run the following from the release directory. Each fit uses the same tapes as its unedited control. This writes a fresh result under `replay/`. [Recorded measurements](controls/standard.json) include per-fit horizons, medians, paired bootstrap intervals and conditional Wilson intervals. [Normalization diagnostics](controls/control.json) explain the many ties.

```bash
(cd replay && uv run --no-project --with numpy --with torch python ../controls/standard.py)
(cd replay && uv run --no-project --with numpy python ../controls/diagnostics.py)
```

## Build the paper

Extract the source archive in a new directory. It contains the compiled bibliography.

```bash
mkdir manuscript
tar -xzf what-random-tests-miss-arxiv.tar.gz -C manuscript
(cd manuscript && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

## Reading small samples

[Wilson 95% lookup](intervals.csv) gives descriptive limits for the small-sample denominators used here. Look up successes and trials together. The table is a calculator, not additional data. Cases sharing a prefix, a program or fitted weights can be correlated. The limits do not establish precision across new training runs. Exact enumerations and proofs have no sampling uncertainty within their stated domain.

## License

Copyright © 2026 Felix Huber. The original paper, figures and accompanying original materials are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). This source-available license includes eligibility restrictions. Preserve the full notice and terms. Third-party materials and dependencies remain under their respective terms. No publication or venue license has been selected on the author's behalf.
