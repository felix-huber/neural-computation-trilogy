"""Recompute the four affected profiles and check every output against full replay."""

from itertools import combinations
from pathlib import Path
import numpy as np

x = np.arange(16)
base = np.array(
    [(x + i) % 16 for i in [1, 3, 5, 7, 9, 13]]
    + [15 - x, abs(x - 7), abs(2 * x - 15), x // 2, (x * 2).clip(0, 15), x // 3 * 3]
    + [np.minimum(x, k) for k in [4, 8, 11]]
    + [np.maximum(x, k) for k in [4, 8, 11]]
    + [np.where(x < 8, x + 8, 15 - x), x % 4 * 4 + x // 4]
)


assert __debug__
root = Path(__file__).resolve().parent
records = np.load(root / "routes.npz")
assert records["seeds"].tolist() == list(range(88130, 88180))
pairs = split = libraries = comparisons = writes = differences = edits = 0
for irow, seed in enumerate(records["seeds"]):
    data = {k: records[k][irow] for k in records.files}
    slot = int(data["edited"])
    bank = [[int(base[b, base[a, x]]) for x in range(16)] for a, b in data["code"]]
    addresses = data["h"].astype(int)

    def profile(r):
        return [bank[4 + r % 4][v] for v in bank[r // 4]]

    old = [profile(r) for r in range(16)]
    cache = old.copy()
    prior = bank[slot]
    touched = [r for r in range(16) if slot in (r // 4, 4 + r % 4)]
    assert len(touched) == 4
    for new_value, key in [(bank[8], "newer"), (prior, "f")]:
        bank[slot] = new_value
        for r in touched:
            cache[r] = profile(r)
            writes += 1
        assert np.array_equal(cache, data[key])
        answers = np.asarray(cache)[addresses]
        assert answers.shape == (1536, 16)
        assert np.array_equal(answers, data[key][addresses])
        comparisons += answers.size
        if key == "f":
            assert cache == old
            continue
        edits += int(np.count_nonzero(answers != np.asarray(old)[addresses]))
        differences += sum(a != b for a, b in zip(cache, old))
        bits = lambda v: "".join("1" if x >= 8 else "0" for x in v)
        found = False
        for i, j in combinations(range(16), 2):
            if bits(old[i]) != bits(old[j]):
                continue
            pairs += 1
            if bits(cache[i]) != bits(cache[j]):
                if split == 0:
                    print(
                        "First witness",
                        seed,
                        slot,
                        i,
                        j,
                        bits(old[i]),
                        bits(cache[i]),
                        bits(cache[j]),
                    )
                    print("At x=3:", old[i][3], old[j][3], cache[i][3], cache[j][3])
                split += 1
                found = True
        libraries += int(found)
print("Matching pairs, split pairs, libraries:", pairs, split, libraries)
print(
    "Recomputed profiles, changed profiles on forward edits, changed integers, comparisons:",
    writes,
    differences,
    edits,
    comparisons,
)

assert (pairs, split, libraries) == (55, 23, 19)
assert (
    differences == 199 and writes == 400 and edits == 271776 and comparisons == 2457600
)
