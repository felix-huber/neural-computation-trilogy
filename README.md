# The Science of Consequence

Two programs make the same sixteen binary decisions. Change a procedure they share and their answers diverge. What must a machine remember to revise its work?

| Read | Question | Pages |
|---|---|---:|
| [Prologue · The Price of a Future](00-prologue.pdf) | When does a result need to be computed again? | 1 |
| [I · What Random Tests Miss](01-what-random-tests-miss.pdf) | Which test would expose a difference? | 8 |
| [II · Move the Frame](02-move-the-frame.pdf) | Which address must travel with a value? | 8 |
| [III · Keep the State](03-keep-the-state.pdf) | What must survive rollback, revision and learning? | 10 |

Follow the shared example from [learning from binary replies](01-what-random-tests-miss.pdf#page=7) through [identifying 80 addresses](02-move-the-frame.pdf#page=7) to [updating four of sixteen routes](03-keep-the-state.pdf#page=10).

For two different error guarantees, compare [identifying a formula from noisy replies](02-move-the-frame.pdf#page=8) with [preserving a mistaken assignment perfectly](03-keep-the-state.pdf#page=5).

## Reproduce the results

[Selected code, data and Lean proofs](reproduce/README.md) · [Snapshot cited by the PDFs](https://github.com/felix-huber/neural-computation-trilogy/tree/752d22c383ea9e581ac9f4a0a7b02ba1bb57485e/reproduce)

```sh
uv run --with numpy --with scipy python -B reproduce/check.py
uv run --with numpy --with torch python -B reproduce/03-state/nonlinear/trace.py
```

The second command reproduces [Paper III, Appendix E](03-keep-the-state.pdf#page=9). Within each initialization, 512 histories have identical parameters and momentum at every step. Withdrawing one example separates all 512 scores on a fixed query. Every score still has the same sign.

For Figure 1 of Paper III, the release includes the saved aggregate counts and evaluation code. Repeating the 125M model inference requires a checkpoint that is absent from this release.

Felix Huber · 28 December 2026 · [MIT + No Capture 1.1](LICENSE)
