# Move the Frame

**Exact Mutable Computation Through Canonical Address Transport**  
Felix Huber

[Paper](move-the-frame.pdf) · [Typesetting source](move-the-frame-arxiv.tar.gz) · [Metadata](metadata.txt) · [Private companion repository](https://github.com/felix-huber/neural-computation-trilogy)

An inventory can keep values in place when their names move. Sections 2–4 derive the rule, show why two disjoint swaps can interfere under reflection, and give a construction that tests only the endpoints. The operation controls are learned. The signed codebook and the endpoint routing rule are supplied at evaluation.

## Reproduce the results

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

Extract the source archive and run `tectonic --untrusted move-the-frame.tex` from the extracted directory.

## Reading small samples

[Wilson 95% lookup](intervals.csv) gives descriptive limits for the small-sample denominators used here. Look up successes and trials together. The table is a calculator, not additional data. Cases sharing a prefix, a program or fitted weights can be correlated. The limits do not establish precision across new training runs. Exact enumerations and proofs have no sampling uncertainty within their stated domain.

## License

Copyright © 2026 Felix Huber. The original paper, figures and accompanying original materials are distributed under [MIT + No Capture 1.1](LICENSE) (SPDX `LicenseRef-MITNC-1.1`). This source-available license includes eligibility restrictions. Preserve the full notice and terms. Third-party materials and dependencies remain under their respective terms. No publication or venue license has been selected on the author's behalf.
