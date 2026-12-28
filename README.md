# The Science of Consequence

Two programs make the same sixteen binary decisions. Change a procedure they share and their answers diverge. What must a machine remember to revise its work?

| Read | Question | Pages |
|---|---|---:|
| [Prologue · The Price of a Future](00-prologue.pdf) | When does a result need to be computed again? | 1 |
| [I · What Random Tests Miss](01-what-random-tests-miss.pdf) | Which test would expose a difference? | 8 |
| [II · Move the Frame](02-move-the-frame.pdf) | Which address must travel with a value? | 8 |
| [III · Keep the State](03-keep-the-state.pdf) | What must survive withdrawal? | 10 |

## Three tests to try

* [I, p. 7](01-what-random-tests-miss.pdf#page=7). A short cycle defeats a network that survives every constant input tested. Check why correcting it only twice suffices over this 262,145-step run.
* [II, p. 6](02-move-the-frame.pdf#page=6). Remove the power to move a write. Which change to a digit still forces the machine to retain the entire revision record?
* [III, pp. 8–9](03-keep-the-state.pdf#page=8). All 40,320 training orders implement the same map. Test which withdrawals separate them and why it costs ten adaptive experiments to learn six bits.

Follow the example from the prologue through [learning from binary replies](01-what-random-tests-miss.pdf#page=8), [identifying shared addresses](02-move-the-frame.pdf#page=7) and [updating four of sixteen routes](03-keep-the-state.pdf#page=10).

## Reproduce the results

Each PDF includes a small **checks.zip** attachment. For readers without attachment support, [the same checks and instructions](reproduce/NEW.md) are in the reproduce directory. The [full selected reproduction guide](reproduce/README.md) lists additional data, code and proofs. Run the following from the directory containing this guide.

```sh
uv run --with numpy --with scipy python -B reproduce/check.py
uv run --with numpy --with torch python -B reproduce/03-state/LastChance8.py
python3 -B reproduce/03-state/interview.py
lean reproduce/03-state/Thresholds.lean
```

[Figure 1 of Paper III](03-keep-the-state.pdf#page=2) has saved aggregate counts and evaluation code. Fresh inference would require the missing 125M checkpoint. The erasure run also changed chunking.

Felix Huber · 28 December 2026 · [MIT + No Capture 1.1](LICENSE)
