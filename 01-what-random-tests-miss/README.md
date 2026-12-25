# What Random Tests Miss

**When Drift Corrections Help Random Inputs and Hurt Repeated Ones**  
Felix Huber

[Read the paper](what-random-tests-miss.pdf) · [Typesetting source](what-random-tests-miss-arxiv.tar.gz) · [Metadata](metadata.txt)

We studied one family of label-free drift corrections. Of 42 models, 33 maintained 95% accuracy longer on random inputs. In 12 of those 33, the earliest error across repeated moves came sooner. The 24-state certificate in §14 gives a separate example of a guarantee for every finite input under projection.

## Reproduce the results

The [trilogy documents repository](https://github.com/felix-huber/neural-computation-trilogy) is private and currently empty. Use the archives in this directory for reproduction.

Use a clean directory with uv, elan, a C11 compiler and Git. The three companions cover different questions.

| Archive | Contents |
|---|---|
| [Original experiments](what-random-tests-miss-reproduce.tar.gz) | Stored measurements, deployment checks, 53 Lean declarations and fault tests |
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

## Build the paper

Extract the four-file source archive in a new directory. It contains the compiled bibliography.

```bash
mkdir manuscript
tar -xzf what-random-tests-miss-arxiv.tar.gz -C manuscript
(cd manuscript && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

## Licensing

The trilogy plans to use [MIT + No Capture 1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) for eligible original text, figures, code, Lean proofs, benchmarks and weights. It permits commercial reuse by eligible parties, with exclusions and notice requirements in sections 1 and 2. Third-party material retains its own terms. This summary describes the plan and grants no license by itself.
