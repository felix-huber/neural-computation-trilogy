# Move the Frame

**Householder Reflection Limits, Savepoint Transport and Exact Revision State**

[Which operation travels with a symbol?, p. 12](move-the-frame.pdf#page=12) separates checking a translation from identifying the operation that combines two writes. [Interpreter and audit](../studies/LastInterview50/README.md)

[Editable answers and undo, pp. 10–11](move-the-frame.pdf#page=10) counts revisable states, transports edits into a sixteen-byte table and prices an undo chosen later. [Finite diagnostics](../studies/TwoSides50/README.md) · [Decision checks](../studies/Decision/README.md)

[Editable last-write records and omission, pp. 8–9](move-the-frame.pdf#page=8) characterizes editable last-write records when the frame schedule is fixed, then derives a different transport rule for deleting a decay step. [Exact encoder](../studies/LastWrite/codec.py) · [Enumeration](../studies/LastWrite/counts.json) · [Omission study](../studies/FutureChoice/README.md). The cost excludes a shared frame schedule. The neural study compares predictions to replay, with no claim of bitwise equality.

[Which distinctions survive a change of symbols?, p. 8](move-the-frame.pdf#page=8) shows how a choice of addresses can make parity visible through equality. A [four-record obstruction](../studies/BitProof/Witness.lean) rules out recovery with a single fresh query for every invariant message on the specified layout.

[The reference-shift experiment](move-the-frame.pdf#page=7) tests an additional invariance on a frozen reader. [CPU studies](../studies/cuts/README.md) include all five held-out surfaces and six extra surfaces.

Felix Huber

[Paper](move-the-frame.pdf) · [LaTeX source](source/move-the-frame.tex) · [Metadata](metadata.txt) · [Public repository](https://github.com/felix-huber/neural-computation-trilogy)

Two disjoint swaps can move every query to the wrong valid key, even when the keys are nearly orthogonal. With the same learned controls and 500 Gaussian keys, reflections recover 54 values and the endpoint rule recovers all 500. The keys and rule are supplied. Section 5 shows how a rollback can recover every value and still assign it to the wrong name.

The [three-seed replay](data/triples.py) extends the alternating swaps to 8,192 pairs. The [age reconstruction](data/ages.py) counts reads at least a million steps old and reports the median for each stream. The [query-margin audit](data/traces.json) and [answer-only evaluation](data/query_boundary.jsonl) use separate checkpoint files. Their seed numbers alone do not link their results.

## Reproduce the results

Run `python3 restore_frame.py` for the additional rollback test. It checks all four-name, two-value snapshots under every pair of saved and current address permutations. It enumerates the 36 logical pairs of two balanced snapshots and checks all seven command sequences of length zero through two. The restoration and observation propositions are proved in the manuscript. The Lean results cover the previously specified executors.

[The permission test](move-the-frame.pdf#page=5) labels one red and one blue cell writable. It enumerates all 576 ordered pairs of frames, including equal frames. Of 96 pairs that agree on all current reads, 72 disagree on a permitted color flip. Transporting both color and permission preserves every assignment.

The diagram in Figure 1 and the chart in Figure 2 can be rebuilt with `uv run --with pymupdf python figures.py` from the parent directory. The figure counts all 9,216 cases in the four-name test.

This revision adds a separate Python check. The archived experiment logs refer to the original edition.

Use Lean 4.37.1 and Python 3.11 or later. Run from this directory. The strict check needs only Lean and Python's standard library. The additional CPU checks require NumPy and PyTorch.

```bash
shasum -a 256 -c SHA256SUMS
./reproduce.sh --strict
python3 data/check_tables.py
uv run --no-project --with numpy python data/ages.py
uv run --no-project --with numpy --with torch python data/routing.py
uv run --no-project --with numpy --with torch python data/packing.py
uv run --no-project --with numpy --with torch python data/query_boundary.py data data/boundary.tar.gz > boundary-results.jsonl
diff -u data/query_boundary.jsonl boundary-results.jsonl
```

| Evidence | What the check establishes |
|---|---|
| [Strict check](strict.log) | Builds the included Lean proofs, checks declared axioms, rejects planted faults, checks archived data, and runs an array versus substitution comparison. |
| [Routing](data/routing.py) | Runs frozen controls on the all-address stream, four constructed examples and 24-query panels. The panels share prefixes and seeds share inputs. |
| [Value ages](data/ages.py) | Reconstructs birth times on both protected streams per seed. Recounts [unprotected tapes](data/midrun.json) conditionally on survival. Long-run model accuracy and CPU timings are archived observations. |
| [Controller cutoffs](data/query_boundary.py) | Replays 96 bodies per seed from the included weights. The last element of each triple counts complete register files. |
| [Two event counts](data/check_tables.py) | Matches checkpoint digests, records both parity counts, and checks panel totals and the five binary files. The logs do not establish why event counts differ. |
| [Packing](data/packing.py) | Runs all four-step suffixes for the 143-byte format. The separate 223-byte Lean program contains the seed-17 byte array. |

The CPU scripts run on supplied weights. They do not train models. The six continuous-key records use neutral labels for internal checkpoint names, keeping their recorded digests and measurements. The signed codebook proof covers writes and swaps. The substitution proof assumes decoded hard instructions. Neither proof establishes correct neural timing. For raw state costs see Section 6.

## Build the paper

Compile directly from `source/`: `(cd source && tectonic -X compile move-the-frame.tex --outdir ..)`.

## Reading small samples

[Wilson 95% lookup](intervals.csv) gives descriptive limits for the small-sample denominators used here. Look up successes and trials together. The table is a calculator, not additional data. Cases sharing a prefix, a program or fitted weights can be correlated. The limits do not establish precision across new training runs. Exact enumerations and proofs have no sampling uncertainty within their stated domain.

## License

Copyright © 2026 Felix Huber. The original paper, figures, prose, and trained weights are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). Original verification, diagnostic, and reproduction scripts and Lean proofs are separately licensed under the standard [MIT License](../LICENSE-CODE) (SPDX `MIT`). Third-party materials and dependencies remain under their respective terms.
