# The price of choosing later

Read FutureChoice.pdf and Literature.md. The new positive bound on page 7 complements the impossibility example on page 4. No research priority claim is intended. Keep private.

## Reproduce

Studio CPU reference environment was macOS arm64, Python 3.14.6 with PyTorch 2.16.0 and NumPy 2.5.5 and Lean 4.37.1 with Mathlib. All neural replays use one Torch compute thread and CPU weights. No training or network is needed with dependencies installed.

    python3 -Bu replay.py

For Lean too, from a matching Mathlib workspace with the Python environment active, pass the absolute path to the unpacked file.

    lake env python3 -Bu /path/to/FutureChoice/replay.py --lean

Replay stages run in an isolated temporary directory and compare JSON to the included receipts. Lean diagnostics and floating-point receipts are environment dependent. Inspect changes rather than silently relaxing comparisons. The typesetting command is tectonic FutureChoice.tex.

- order.py checks the rank bound and existence of a supported witness for every nonzero four-bit Boolean discrepancy table. Its counts rows give minimum edits, eligible sites, total rank loss and multiplicity. For related linear representations see [Kiefer on weighted automata](https://arxiv.org/abs/2009.01217) and [Agrawal et al. on low-support concentration with invertible factors](https://www.iitgoa.ac.in/~arpita/articles/AGKS13_DeltaDistance.pdf#page=14). Page 7 fixes the ordinary branch and considers actual edited positions. The literature search was selective.
- algebra.py uses exact integer arithmetic with noncommuting two-dimensional updates. It tests the local inverse, omitted transport and reversed order controls.
- edits.py evaluates all 4,096 masks per model. The primary panel excludes the baseline and the twelve single omissions. All methods use the identical mask. Whole-history here means agreement of all seven probed digit argmaxes against replay. Keys and values for rebuilding the slots are explicitly supplied.
- horizon.py is the repeated-write instability control. Differences in the ordinary endpoint or one omitted endpoint suffice to keep the archive distinguishable. This script uses n repeated identical suffix events, so omission of any one gives the preceding endpoint. Omitting the initial differing event gives identical histories by construction.
- erasure.py uses a varied suffix. It compares all terminal state tensor bits and rechecks every single omission by reconstructing the shorter sequences in a separate batch. Prefix length is selected on the same stream. The reader only receives those endpoints.
- reset.py checks a bounded monotone reset on the fixed kernel. It also checks the event decoder, a packed 32-request construction and a separate four-event continuous trace. The later reply comes from the source sequence. Event IDs could be stored directly. The archive size excludes shared tables, model, program, state and metadata.
- proof.py compiles FutureChoice.lean, checks axiom reports and separately rejects four finite false claims. See proof.json. Lean does not verify PyTorch or the page 7 theorem.

The five C checkpoints and train.py, experiment.py, frame.py and blind.py came from the private OneMachine bundle. They supply the original first-block model and calibration helpers. Run the new replay entry point for this note. The earlier bundled experiment drivers are not stages of this study.

Additional sources for pages 4–6 include [Volkov on synchronizing automata](https://arxiv.org/abs/2508.15655), [Roughgarden on one-way Index](https://timroughgarden.org/w15/l/l2.pdf), and [MacKay et al. on reversible RNNs](https://arxiv.org/abs/1810.10999).
