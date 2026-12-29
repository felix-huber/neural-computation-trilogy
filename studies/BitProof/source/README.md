# Learn where to look before learning what to store

A writer can sometimes make a hard prediction easy by changing which observations it collects. This experiment separates selecting observations, computing a protected bit and paying for fresh evidence. The address search is a finite design algorithm supplied with the family of possible functions. It is not autonomous neural invention.

## What moved

A record stores seven digits of a shifted sum, difference or product modulo n. An address (u,v) chooses where to evaluate the function. At n=10 the 300 settings collapse to 120 complete input-output functions. A reliable side bit is written before corruption. Zero, one or two of the seven digits are then replaced with arbitrary different digits. The reader knows the address set and the function family. It must identify the entire original function with at most one fresh, truthful query. All figures using cases exhaust the indicated finite panel. Reuse across panels does not create independent samples.

The starting layout is (0,0), (0,1), (1,0), (1,1), (0,2), (1,2), (2,3). Identical corrupted words can admit four different products. In each of the 25 hardest groups, every ordinary address splits the four possibilities 3 to 1. To leave at most one fresh question, the saved bit must split each group 2 to 2.

A search held (0,0) fixed and changed one of the six remaining addresses to any of 93 unused positions. The bit asks whether the new observation equals the first. Of 558 candidates, 18 balanced every training quartet. Exactly one also preserved minimum distance at least three between the seven-digit records. It moved (0,1) to (0,5). Search time on Studio was 2.48 ms given the hard groups and specification, excluding their discovery. Repeating the selection on five folds with 20 training quartets per fold produced the same unique solution each time.

### Why it works

For n=2p and a shifted product evaluated at (0,0) and (0,p), the outputs are ab and ab+ap modulo 2p. They agree exactly when a is even. This statement survives any common injective renaming of output symbols. Probe.lean proves it for every positive p. The identity concerns multiplication. Exhaustive checks separately test the mixed family. Also, in any seven-address quartet where each address isolates one world, assign each world its minority count. Pairwise distances are sums of two counts. If each distance is at least three and the counts total seven, each count is at most two. The coordinatewise majority is thus within two errors of all four. Lean checks the count implication. The connection to the majority word is the argument just given.

The writer can ignore symbol names. The decoder still needs the applicable codebook and reliable fresh access. A single shared relabeling of all digits preserves equality, Hamming distances and the existence of separating probes. Arbitrarily changing names between slots or withholding the codebook is outside this guarantee.

## What the neural writers learned

Five seeds, one full fit and five held-out folds per seed, two input features and two address layouts give 120 small network fits. Each network uses a 32-unit tanh layer, a scalar threshold and Adam. The loss pushes the middle two sorted logits of each quartet to opposite sides of zero with margin one. No target bit is supplied. Held-out scores count balanced quartet splits. Each seed sees the same five folds. Denominators of 125 signify 25 distinct groups repeated over five seeds.

| Network input | Original, per seed out of 25 | Moved, per seed out of 25 | Totals |
|---|---|---|---|
| One-hot digits | 15, 13, 14, 13, 15 | 21, 20, 17, 15, 17 | 70 → 90 of 125 |
| Pairwise equality indicators | 12, 5, 6, 5, 6 | 25, 7, 12, 11, 11 | 34 → 66 of 125 |

All five original one-hot full fits balanced 25/25 and permitted full-panel recovery. The equality network was variable. Improved held-out totals are descriptive evidence about these folds, not a population guarantee. The address search screens minimum distance using the public codebook including held-out functions. The fold holdout hides their balance objectives, not the existence of those functions. Address selection has stronger access and inductive bias than the network. The paired neural comparison uses the same seed and objective within each feature family.

A second symbolic control searched all 2^21 XOR combinations of pairwise equality tests on the original slots. It found 256 balancing masks. Picking the fewest comparisons then lowest mask index gave eight comparisons, 5,385 fresh reads and no unresolved cases on the fitted decimal panel. Fold-specific selection gave only 13/25 held-out balanced groups. A perfect fit and low cost on the development panel can conceal weak transfer.

## Try to break it

The choice (0,n/2) for new even moduli was a human generalization of the decimal discovery. The equality writer resolved the full panels at 10, 14, 22 and 26 with at most one fresh query. At 18 it left 288 cases across 72 ambiguous groups. The parity identity remained correct. The concealed distinctions came from shifts sharing a residue modulo three. On this failure we searched 21 extra equality terms to XOR into the original bit. Only one fixed every case at 18. It compares (0,0) and (0,2). That also fixed 6. The modified bit left failures at 8, 12, 16 and 30. See repair.json. All of these tests used a single protected bit.

At modulus 30, the transferred rule left 640 cases unresolved. In 22 ambiguous groups all candidate records had the same complete pattern of pairwise equalities. Any writer invariant to arbitrary bijective symbol renaming on a single record must assign all those records the same tag. This follows by extending the bijection between used symbols to the entire alphabet. No function of that equality pattern can repair these groups without different evidence. The witness indices are in stress.json.

### Changing the observations after the failure

The following changes were designed after seeing the failures. These are engineering repairs on an exposed panel, not blind generalization. We moved slot 4 from (0,2) to (0,10) to test divisibility by three, keeping slot 1 at (0,15) for parity. This solved all cases but reduced the minimum unprotected distance to two. We then screened replacements of slot 6 for minimum distance three. Testing in address order, (5,3) left 1,440 unresolved. The next evaluated candidate (7,3) passed. This is a feasible design. No global optimum is asserted.

| Modulus 30 design | Minimum distance | Unresolved of 17,150,400 | Fresh reads |
|---|---:|---:|---:|
| Original arithmetic derivative | 3 | 0 | 139,482 |
| Transferred two comparisons | 3 | 640 | 252,756 |
| Change slot 4 | 2 | 0 | 698,512 |
| Also change slot 6 to (5,3) | 3 | 1,440 | 642,446 |
| Instead change slot 6 to (7,3) | 3 | 0 | 789,204 |

For the final row, let y be the seven pristine values. Store (y[0]==y[1]) XOR (y[0]==y[4]). To recover, find all profiles compatible with the bit and within two substitutions. If multiple profiles remain, query the first address that gives them distinct outputs. Separate C++ code rebuilt all 960 functions, enumerated 17,865 fault patterns per function by absolute replacement, grouped the received words and protected tags, then used an actual fresh answer and checked the decoded identity. Python enumerated errors by modular offsets and checked separability. Both implementations were written by the same author. No independent external replication is claimed.

**Decision.** Use the arithmetic derivative where the writer knows the numeric encoding. On the modulus-30 panel the equality method uses 5.66 times as many fresh reads. Consider designing measurements for equality when a writer receives opaque, consistently named symbols and can choose addresses. If the writer can cheaply invert the vocabulary, compare that alternative before deployment.

## Cost and evidence boundaries

Each design writes seven digits and one protected bit. The compact tag is not the whole system. The function family, query oracle, codebook and chooser are shared. There is no charge here for historical training or external access in milliseconds. Fresh reads are counted and can be priced separately. For a panel of H independent deployments, compare setup plus H times local cost plus total fresh requests times price per fresh request, including the cost of making different initial observations when unequal.

Studio median local times in recover.py for 4,096 sampled decimal cases were 17.45 µs per case for parity, 17.70 for moving one write and 18.11 for the fitted XOR. Each estimate adds median tag-writing and median brute-force serving loop time, including in-memory oracle access. The small timing differences are not evidence of a CPU win. The decimal parity and moved methods took 6,858 and 9,516 fresh reads on the complete panel. Exhaustive mask search took 99.68 ms on Studio. Neural training times, parameter bytes and failed fits are in studio/learn.json. C++ enumeration timings cover synthetic generation, sorting and verification. They do not measure online deployment or energy.

## Replay

From this directory with Python 3, Lean 4.37.1 through elan, and clang++ for the optional full replay

    python3 -B verify.py --lean
    uv run --python 3.14 --with torch==2.16.0 --with numpy==2.5.5 --with scikit-learn==1.9.0 --with scipy==1.18.1 python -B verify.py --live --lean

The first command compares archived measurements, checks the Lean proofs and rejects two false versions. Full replay recomputes the C++ and Python panels, including training. Timings vary. Root results are from an Apple M3 Pro. The studio directory holds Apple M5 Max results and swap observations. All runs used CPUs. No manuscripts, phone apps or previous experiments were changed.
