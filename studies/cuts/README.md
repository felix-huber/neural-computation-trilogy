# Which checks can disappear?

Use a fresh copy. The scripts write results beside themselves. The five earlier research lanes under ../Residual250 are an archive. This directory contains the extensions, including new runs on Mac Studio CPU. Arrays describe restricted templates. Timings are local elapsed seconds. Trial counts across templates or training seeds share underlying examples.

## Arithmetic and early stopping

Run from this directory. The supplied formats.npz contains the 16 captures. bridge.npz is also available in ../projection with its capture program. Model loading is unnecessary to rescore these arrays.

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python3 -B independent.py
    python3 -B proof.py
    uv run --with numpy==2.5.5 python -B sweep.py
    uv run --with numpy==2.5.5 python -B audit.py
    uv run --with numpy==2.5.5 python -B cross.py
    uv run --with numpy==2.5.5 python -B spectrum.py

Use Lean 4.37.1 on PATH or in ~/.elan/bin. Stop.lean checks the abstract stopping equivalence, the parity inequality, and the period extension from finite distances. proof.py also tests three invalid alterations. independent.py separately generates all profiles and enumerates 4,851 fixed triples, the adaptive rule, 120,000 translated behavior checks, all 7,140 pair distances on the periodic witnesses and all 24 distinct prefixes. It provides the finite inputs for the analytic proof. The code check is separate from Lean.

Experiments and evidence in reading order

1. probe.py constructs fixed lists targeting distances 3, 5, 7 and 9 from exact profiles. panels.json records the lists. cycle.py finds one period and a distinct permutation. sharp.py separately searches each error budget. The paper's period and the neural panels differ.
2. repair.py tests exact, packed, shifted, refitted and native observations, including repeated replies, 18,900 single substitutions and a two-error counterexample.
3. formats.py captures the first pre-MLP residual of 332 expressions per space pattern. Each format has 32 calibration anchors and 300 different examples. The host knows the grammar and evaluates the recovered fields.
4. sweep.py replays all 16 tables. Fixed plans store calls per start in sweep.json. The stop field stores total calls across 300 starts. Counts in audit.json are always totals in the order correct, wrong, refused, calls.
5. audit.py shares the activation reader and independently implements address translation, ground truth, prefix decisions and the three-way adaptive experiment. It compares all 4,800 outcomes to completion at radius two. Independence of errors is unnecessary. The guarantee preserves the full decoder's output even if the true world was eliminated.
6. cross.py compares multiple layouts as redundant channels. The same 300 starts recur. No ensemble is selected on a fresh population.
7. frames.py uses exit.py and read.json. It tests five leave-one-format-out transfers, centering, matched references, shifted calibration distributions, ten-way agreement and six additional formats. frames.txt records the run. The guard checks invariance among supplied shifts.
8. handoff.py, read.py and exit.py reproduce the prefix and final-vector transplants, independent readers and prefix bypass on a second task. The study uses only digit decisions. capture.json identifies the frozen checkpoint. The copy experiments come from the earlier TenTurns suite. Run handoff before read and read before frames.
9. spectrum.py audits the proposed 57-byte expression. The 1-D example fails indexing. With 500 random 16 by 16 arrays, sign inversion changes no decisions. Of 570 integer powers, 544 differ from arbitrary precision. Computing those powers exactly before float conversion changes 417 predictions. No labels were supplied. This is a portability check, not classifier accuracy.
10. three.py trains the supplied byte model with repaired validation and a triangular scan. compare.py checks the serial scan and gradients. guard.py times a precomputed affine replacement with an empirical margin fallback. The validation maxima violate the calibration estimates in all three seeds.
11. branches.py tests four systems with common data, learned parameter count, seeds and optimizer steps. paired.py refits the mixed system and alternates full and gated inference. These are byte-level pilots. The slots are defined by a supplied algorithm. Host prefix restore supplies rollback. The generated key task has a perfect last-write shortcut. No trained controller selects operations, and no application integration is implied.

## Optional regeneration

Neural runs used CPU PyTorch 2.16.0 and Transformers 5.27.1. Use the same offline Qwen2.5-Coder-0.5B-Instruct snapshot named in capture.json under the standard Hugging Face cache. Run formats.py, handoff.py, read.py, exit.py and frames.py in that order. The copy experiments require no external corpus. capture.py is the earlier arithmetic capture helper. Refit and compare counts after regenerating any arrays. Different kernels can shift near ties.

For the byte studies obtain only the beginning of TinyStories. block.py checks the external data digest and the split before training. The first 500 stories are training and the following 50 are validation. No dataset or model weights are distributed here.

    curl -fsSL --range 0-1048575 https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-train.txt -o corpus.part
    python -B three.py
    python -B compare.py
    python -B guard.py
    python -B branches.py
    python -B paired.py

Full and gated byte predictions share the same trained mixture. The gate preserves the winning byte, so it does not supply a separate normalized language loss. Language timings include model forward and decision work on prebuilt batches. They exclude loading, tokenization and training. Raw training durations and comparison rounds are included. An inference gain requires a reduction after charging the gate and fallback. No energy measurement was made.

