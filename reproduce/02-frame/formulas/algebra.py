"""Learn a sparse implicit relation, pack it into three bytes, solve any coordinate."""

import math, itertools, functools
import numpy as np

assert __debug__
powers = list(itertools.product(range(3), range(3), range(2)))


def pack(terms):
    out = []
    for p, c in terms:
        if c:
            out.append(powers.index(p) * 8 + (abs(c) - 1) + 4 * (c < 0))
    assert 1 < len(out) <= 3 and max(out) < 144
    return bytes(out + [255] * (3 - len(out)))


@functools.lru_cache(None)
def terms(code):
    assert len(code) == 3 and all(i < 144 or i == 255 for i in code)
    return tuple(
        (powers[i // 8], (i % 4 + 1) * (-1 if i & 4 else 1)) for i in code if i < 144
    )


def catalog():
    # Up to three nonzero terms. Remove coincident signed scales and common monomials.
    rows = []
    for size in (2, 3):
        coeff = [
            s
            for s in itertools.product([-4, -3, -2, -1, 1, 2, 3, 4], repeat=size)
            if s[0] > 0 and math.gcd(*s) == 1
        ]
        for js in itertools.combinations(range(len(powers)), size):
            ps = [powers[j] for j in js]
            if any(min(u) != 0 or max(u) == 0 for u in zip(*ps)):
                continue
            for cs in coeff:
                rows.append(pack(zip(ps, cs)))
    mat = np.zeros((len(rows), 18), dtype="i8")
    for j, c in enumerate(rows):
        for p, a in terms(c):
            mat[j, powers.index(p)] = a
    return rows, mat
