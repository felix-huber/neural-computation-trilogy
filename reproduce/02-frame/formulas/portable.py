"""Index each observed triple with all three arithmetic modes allowed independently."""

import itertools, json
from pathlib import Path
import numpy as np
from algebra import catalog
from certificate import table, half, ratio, library, encoded


def probe(A, x, y):
    # dyadics, supplied in units of 1/64. Every monomial sum fits in a binary64 integer.
    v = np.array(
        [x**i * y**j * 64 ** (4 - i - j) for i in range(3) for j in range(3)],
        dtype=np.int64,
    )
    assert 12 * max(v) < 2**53
    a, b = -A[:, ::2] @ v, A[:, 1::2] @ v
    if np.any(b == 0):
        return
    with np.errstate(over="ignore"):
        h = (a / b).astype(np.float16)
    if not np.all(np.isfinite(h)):
        return
    h[h == 0] = 0
    return h.view(np.uint16)


def actual_half(A, px, py, dtype):
    x, y = dtype(px / 64), dtype(py / 64)
    a, b = np.zeros((2, len(A)), dtype=dtype)
    with np.errstate(all="ignore"):
        for j, (i, k) in enumerate(itertools.product(range(3), repeat=2)):
            m = (x**i) * (y**k)
            assert np.asarray(m).dtype == dtype
            a -= A[:, 2 * j].astype(dtype) * m
            b += A[:, 2 * j + 1].astype(dtype) * m
        h = (a / b).astype(np.float16)
    h[h == 0] = 0
    return h.view(np.uint16)


def col(A, p):
    e = probe(A, *p)
    if e is None:
        return
    m = np.stack([e, actual_half(A, *p, np.float32), actual_half(A, *p, np.float16)])
    if not np.all(np.isfinite(m.view(np.float16))):
        return
    return m.astype(np.uint32)


def triple_index(letters, ix):
    n = len(letters[0][0])
    m = np.arange(n, dtype=np.int64)
    keys = np.zeros((1, n), dtype=np.int64)
    for i in ix:
        keys = (keys[:, None, :] * 65536 + letters[i][None, :, :]).reshape(-1, n)
    unique, pos, inv = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    if not np.all((pos[inv] % n).reshape(-1, n) == m):
        return None
    return unique, pos % n


def main():
    points = json.loads(Path("half.json").read_text())["clique"] + [[67, 99]]
    codes, A = catalog()
    arrays = [col(A, p) for p in points]
    assert all(v is not None for v in arrays)
    # Check first row mode against independently rounded exact values.
    truth = table()
    assert np.array_equal(
        np.column_stack([v[0] for v in arrays[:4]]), [truth[c] for c in codes]
    )
    fifth = {encoded(c): half(*ratio(c, *points[4], 64)) for c in library()}
    assert np.array_equal(arrays[4][0], [fifth[c] for c in codes])
    counts = []
    # Exhaust all triples of positions and all 27 arithmetic mode assignments per triple.
    for ix in itertools.combinations(range(5), 3):
        data = triple_index(arrays, ix)
        counts.append(len(data[0]) if data is not None else 0)
    print(points, counts)
    assert all(counts)
    # Actual decoder. Look up a single matching column, then verify the other coordinates.
    # Try columns 0 and 1. At least one of the two is intact under the fault contract.
    from collections import defaultdict
    import time

    start = time.perf_counter()
    sets = [[set(map(int, v)) for v in m.T] for m in arrays]
    buckets = [defaultdict(list), defaultdict(list)]
    for k in (0, 1):
        for i, vals in enumerate(sets[k]):
            for v in vals:
                buckets[k][v].append(i)

    def decode(r):
        for k in (0, 1):
            for i in buckets[k].get(r[k], ()):
                misses = 0
                for j, q in enumerate(r):
                    if q not in sets[j][i]:
                        misses += 1
                        if misses > 1:
                            break
                else:
                    return i
        return None

    t = time.perf_counter()
    total = 0
    for i in range(len(codes)):
        base = [int(m[(j + i) % 3, i]) for j, m in enumerate(arrays)]
        for j in range(5):
            r = base.copy()
            r[j] = int(arrays[j][1, (i + 1) % len(codes)])
            if r[j] in sets[j][i]:
                r[j] = 65535
            assert decode(r) == i
            total += 1
    report = dict(
        points=points,
        triple_unique_counts=counts,
        mixed_corruptions=total,
        setup_s=t - start,
        loop_s=time.perf_counter() - t,
    )
    print(report)
    assert total == 340560


if __name__ == "__main__":
    main()
