# When one more observation is exactly enough

For the final seven-address design below, **one fresh read is necessary and sufficient in the worst case**. The baseline design has a four-world witness on which even unlimited advice based solely on within-record equality comparisons cannot guarantee success with one read.

## The contract

For modulus n, a world is one of n(n+2) functions on decimal-style addresses (u,v) with 0 ≤ u,v < n. The possible functions are a+u+v, a+u−v, and (a+u)(b+v), reduced modulo n, with all shifts in [0,n). Identifiers are a for the sums, n+a for the differences and 2n+na+b for products. The reader knows this family. It must identify the world. The function stays fixed.

A writer records seven function values in slot order and one protected bit. At most two of the seven values may be replaced arbitrarily. The bit must be computed before damage and retained independently. A fresh observation is one exact function value at a single legal address selected from the received record and bit. No rereading the hidden profile or returning a composite oracle answer. The output alphabet and decoder codebook must be consistent. A reader may stop immediately if only one world remains.

### Positive theorem

At n=30 use (0,0), (0,15), (1,0), (1,1), (0,10), (1,2), (7,3), numbered from zero. The protected bit is

    (value[0] == value[1]) XOR (value[0] == value[4]).

Let C(y,b) contain exactly the profiles agreeing with the bit and within two Hamming errors of the received word y. A one-read strategy exists exactly if every nonempty C has an address q where the possible replies are pairwise distinct. Necessity follows because two equal replies at the chosen q force the same decoder output. Conversely, choose any such q and invert its replies on C.

Fast.lean proves soundness of the following finite check. Choose a possible true profile x as a pivot for checking only. Every other compatible profile has the same bit and lies within distance four of x by the triangle inequality. Loop over all masks of up to two altered positions. Filter candidates using only known positions. If one question already separates this superset it also separates all later subsets. Otherwise assign each possible symbol at the next unknown position and recurse. At the final position the check requires a separating legal question. The outer enumeration covers every true profile and mask. Importantly the resulting theorem quantifies over received words and bits before choosing the question, then over *all* compatible profiles. The reader never gets the pivot.

* Recovery.sound and Recovery.reader prove the general implication and decoder existence. Recovery.final_ok certifies the positive instance. Recovery.moved_ok covers the decimal moved address, with its single equality bit.
* Limits.lean proves Recovery.zero_impossible. Profiles 0 and 61 respectively store [0,15,1,2,10,3,10] and [0,0,1,2,0,3,28]. Both bits are false. Both permit the received word [0,0,1,2,10,3,10]. They differ as functions. A zero-read decoder would have to return both identifiers.
* The 960 profiles × (1 + 7×29 + 21×29²) substitutions give 17,150,400 possible source/received pairs. The Python and C++ runs independently implemented the arithmetic and enumeration. C++ issued 789,204 reads in total and resolved every case. The exact count is an execution result. The theorem concerns the worst case.

### Negative theorem

Use the previous layout (0,0), (0,15), (1,0), (1,1), (0,2), (1,2), (2,3) at n=30. The following four records all allow [12,12,9,26,24,3,0].

| ID | Shifts | Pristine record |
|---:|---|---|
| 247 | (6,7) | 12 12 19 26 24 3 20 |
| 267 | (6,27) | 12 12 9 16 24 23 0 |
| 567 | (16,27) | 12 12 9 26 14 13 0 |
| 867 | (26,27) | 12 12 9 6 4 3 0 |

All four have only one equal pair, the first two slots. Any function of the full equality matrix consequently sends identical advice, regardless of the number of bits. Any single query has at most three different replies since all offsets are the same modulo ten. The four outputs are therefore confined to one residue class modulo ten within 0…29. Witness.lean checks these claims and proves failure for arbitrary advice types, selectors and decoders in that class. This includes every writer invariant to arbitrary bijective symbol renaming on a single record, because records with the same equality matrix can be mapped to one another by extending their symbol correspondence to a permutation. A writer allowed numeric features or other context is outside this lower bound. In fact the original arithmetic derivative uses fewer reads on this panel.

## What must be taught

At n=10 keep (0,0) and consider pairing it with one previously unused address. Within each product quartet with base offsets (a,b) in 0…4, independently add either zero or five to each offset. The balance criterion asks for two equal and two unequal comparisons of the two measurements. A split of two against two allows each remaining pair to be resolved by a fresh read. It does not alone certify the mixed family or the distance constraint.

**Two deliberate quartets are sufficient and one is insufficient to identify the complete set of balanced addresses under this criterion.** The quartets based at (0,0) and (1,1) select precisely (0,5), (5,0), (5,5), as do all 25. Every single quartet passes at least ten addresses. Only 120 of 300 possible pairs select the correct three addresses. Every one of the 53,130 ways to choose 20 quartets does so. Teaching.lean checks the exact two tests and insufficiency of any single test. enumerate_designs.py independently checks the remaining counts. These are groups of four worlds, not single user examples.

The separate global check uses *all* 120 known profiles. Placement.lean checks the three winners in each of six replaceable slots and selects only (0,5) replacing slot 1 at minimum Hamming distance three. The family has 93 previously unused addresses, giving 558 considered placements before the balance test. This access to the codebook matters for interpreting held-out performance.

### Which part transfers

Write n=2p with p odd. For a quartet with base (a,b), the comparison is between a product and the product shifted by (u,v). Their difference modulo p is uv+av+bu. Equality modulo 2p requires divisibility by p and even parity. The four choices of adding p to each original factor independently cover the four possible parities of the two factors. The parity comparison splits the four evenly exactly when u or v is odd. Together these give the arithmetic predicate splits in Transfer.lean.

Testing (0,0) and (1,1) therefore requires p to divide both uv and u+v. It follows that p divides u². When p dividing a square implies p divides its root, this forces p to divide u and v, which guarantees balance at every base. Without the square condition, the two tests can fail. For p=9 the address (3,6) passes both but fails (1,0). Three tests at (0,0), (1,0), (0,1) imply divisibility of uv, v and u directly and work for every odd p under this criterion. Transfer.lean proves these implications from the arithmetic predicate and the counterexample. The reduction from four actual products to that predicate is the preceding mathematical argument, also checked by enumeration at p=5,7,9,11,13,15,21,25. No claim follows that three tests certify the full record layout at arbitrary moduli.

## Empirical claims and their limits

The fresh Studio replay in bitproof28.log regenerated the numerical experiments from the archived scripts. The original measurements, source, detailed cost exclusions and C++ decoder are in source/. The matched one-hot networks improved on the same held-out groups by 6, 7, 3, 1 and 2 per seed, respectively. Their totals were 70 and 90 of 125. Equality-input networks scored 34 and 66. The 125 evaluations reuse 25 groups across five seeds. The symbolic rule had access to the full family through the distance screen. The study does not establish neural superiority or out-of-family generalization. The modulus-30 layout was repaired on the exposed panel.

The numeric derivative baseline resolved the same 17,150,400 cases with 139,482 fresh reads versus 789,204 for the final equality layout. Choose the numerical baseline if the writer has reliable numeric semantics at comparable cost. The equality result has practical value only under a meaningful interface restriction or a compensating cost advantage. No latency, energy or deployment advantage for a general learning machine is established.

## Verify

Use Lean 4.37.1 via elan and standard Python 3 for the proofs.

    python3 -B verify_proofs.py
    python3 -B verify_proofs.py --quick

Full mode includes the positive modulus-30 certificate and can take several minutes. Quick mode omits only that expensive certificate. Both check three deliberately false variants. To rerun all neural and C++ comparisons too, install clang++ and use the pinned Python environment.

    uv run --python 3.14 --with torch==2.16.0 --with numpy==2.5.5 --with scikit-learn==1.9.0 --with scipy==1.18.1 python -B verify_proofs.py --live

Lean trust boundary. The general checker proof, the decoder argument, zero-read obstruction, negative witness and decimal teaching statements do not use native_decide. The large positive layout checks, placement check and a targeted rejection use Lean native_decide, so their evaluation trusts Lean's native computation mechanism. The proof files print dependencies. There are no unfinished proofs. Recovery.lean is the slower reference certificate (first.log). Fast.lean tries question zero first and was checked separately (verifyfast28.log). Limits.lean is appended by the runner to use their common definitions. The standard library Python audit recomputes every placement distance. The work was checked by one author using multiple implementations and two CPUs, not an external replication.
