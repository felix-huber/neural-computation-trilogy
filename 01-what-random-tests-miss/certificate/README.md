# Seed 233 · Projection after each transition

Run `./check.sh` here with uv, elan and Git installed. The first run may download Python packages, Lean 4.37.1 and the Mathlib cache. The manifest fixes the Lean dependencies. All six project modules are supplied as source.

The Python check reads the four tensors in `weights.pt` and the exported centers in `SpinProofs/RawWeightsData.lean`. It checks the 984 scalar bounds and the 24 by 3 transition table. It also shifts each tensor separately to test rejection. This numerical bridge uses PyTorch and NumPy outside the Lean kernel.

The theorem `SpinProofs.RawWeightsR11.rawS233_end_to_end_all_word_exact` quantifies over real parameters in the stated box. For every start and word, projecting each update onto the nearest center implements the finite transition rule and gives the correct tied-decoder argmax. The score gap at centers exceeds 6.55. The result does not cover free-running continuous trajectories or deployed floating-point arithmetic.

`Audit.lean` prints the axioms of the all-word result, its center witness and the two fault refutations. Expected dependencies are propext, Classical.choice and Quot.sound. These checks are independent of the original 53-declaration replay.
