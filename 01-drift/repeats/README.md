# Paired CPU replay

Extract both experiment tarballs into the same directory. With uv installed, run `./repeats/replay.sh` there. It writes five core results and six additional summaries beside the archived records. Ten files are compared byte for byte. The spectral-cap check compares all crossings exactly and allows floating-point roundoff in the radius. The additional tests use up to three CPU workers. It uses the project and pinned dependencies of the original experiment archive. Other numerical backends may change individual crossings. Check any mismatches before interpreting counts.

For a quick check without recomputing trajectories run `python3 repeats/verify.py`, `python3 repeats/panels.py` and `python3 repeats/example.py`. To render Figure 1 from archived records run `cd repeats` followed by `uv run --with matplotlib python plot.py`.

## Development
The array file expanded.npz holds frozen numerical exports for 42 eligible fits. The arrays m, j, g, c and s are the original, joint, guarded, regenerated random-direction and skew-only transition matrices. Vector v is the normalized start, w and bias give the readout, table gives successors, n counts blocks, and seed identifies the fit. The replay reconstructs the guarded edit from the unedited blocks and tests it against g. The joint and control edits are supplied as arrays. The random-direction matrices differ in their random horizons from the earlier experiment on 41 fits. Section 8 gives both results.

In serial.jsonl each arm has three elements. The first is the first step below 95% accuracy over 128 uniform walks. The list records the first wrong step on each constant input. Its minimum is the repeat horizon. The final scalar gives the earliest wrong step on any random walk. The random tape uses chunks of 512, seed 99991225 and the same inputs for each edit. The 210 constant inputs start at identity. The separate cycles.json holds float32 and float64 prefix-scan checks for m, j and g.

## Transfer
The transfer.npz file supplies the numerical inputs for the 17 previously eligible transfer models. The replay compares each set of unedited weights with its original digest, recomputes g and checks the 34 random horizons on seed 2026122599. File transfer.jsonl uses the same schema with arms m and g. The analysis of repeats was added after the original random experiment.

Optional CPU refit from the extracted parent directory, using the original scripts and settings for the 17 eligible configurations only, runs with

```bash
uv run --project what-random-tests-miss --frozen python repeats/refit.py
uv run --project what-random-tests-miss --frozen python repeats/transfer_repeats.py --refit
```

This optional refit reproduced 17/17 numerical weight digests on a Mac Studio. A different Mac produced different digests in an initial partial run. The second command rejects such mismatches. Standard replay uses the supplied arrays, independent of exact training reproducibility.

## Matched path counts
The subsets.jsonl and extra.jsonl records cover the 12 development and six transfer reversals. The x and y arrays store each random word's first failure before and after the edit, capped with sentinel 65537. Each row gives the number of subsets of the indicated size with a later or earlier first failure, and the total. The script counts by distinct first failure times and independently by the first minimizing index with ties broken by position. The subsets overlap. They are sensitivity checks within a fixed panel.

## New input samples and interventions

From the parent of both extracted directories, run any check with `uv run --frozen --project what-random-tests-miss python repeats/tapes.py`, substituting the script name below. The corresponding .txt files record expected results. Each model retains its original start, weights and decoder except for the stated intervention. The new tests are exploratory.

- `tapes.py` draws 128 words for each of seeds 72001, 72002 and 72003 on both panels. The last row of each panel gives the intersection of reversal IDs with the original sample.
- `periodic.py` checks all ordered alternating pairs until the first failure across pairs. It also compares single-move return displacements to the direction of change in repeat horizons, omitting exact ties in either quantity. The higher count of longer or shorter horizons gives the best constant-direction comparator on those same moves.
- `components.py` estimates a common left factor from all moves in float64. It replaces that factor by each polar component, then scores the resulting matrices in float32. Summary rows 2, 3 and 4 give the full, rotation-only and stretch-only edits. Detailed rows contain ID followed by baseline, full, rotation and stretch results. Each result contains the random crossing and a list of first errors in generator order.
- `crossover.py` tests just the 18 original reversals. In both arrays, columns give baseline, full edit, edited length with original direction, and edited direction with original length. Random entries are T95, repeat entries are minima. The two hybrids affect readout only. Prefixes use the exact same input as their parent trajectories. A value one above the cap indicates censoring.
- `cycle_swap.py` recomputes both endpoints and the four prefix interventions on the original 18 reversals. The float64 array lists baseline, edit, edited complete cycles, edited suffix, edited first half and edited last half. In the half controls the edited segment has floor(t/2) steps. Each result is the earliest incorrect prefix across all constant moves. Each prefix defines its own intervention. The orders array gives the move orders at the edited minimum. The script checks odd and even prefix lengths using a doubling map to count edited steps.
- `radius.py` tests the additional spectral cap on both full panels. Baseline, edited and guarded arrays are [T95, shortest repeat]. The cap rescales a whole matrix, including coordinates untouched by the original edit. `check_interventions.py` checks the resulting crossings against radius.jsonl, tolerating roundoff in the displayed eigenvalue diagnostic. It also checks the hybrid inputs and panel counts.
