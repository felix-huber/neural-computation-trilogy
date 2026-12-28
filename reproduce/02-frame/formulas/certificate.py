"""Pure Python independent enumeration and exact rational rounding. No numpy or algebra import."""

import itertools, math, json
from pathlib import Path

assert __debug__


def library():
    p = list(itertools.product(range(3), range(3), range(2)))
    for n in (2, 3):
        for ex in itertools.combinations(p, n):
            if not all(min(seq) == 0 < max(seq) for seq in zip(*ex)):
                continue
            for cs in itertools.product(range(-4, 5), repeat=n):
                if cs[0] <= 0 or 0 in cs or math.gcd(*cs) > 1:
                    continue
                yield tuple(zip(ex, cs))


def encoded(c):
    return bytes(
        [(6 * i + 2 * j + k) * 8 + abs(a) - 1 + 4 * (a < 0) for (i, j, k), a in c]
        + [255] * (3 - len(c))
    )


def half(n, d):
    assert d
    if n == 0:
        return 0
    s = int((n < 0) != (d < 0)) << 15
    a, b = abs(n), abs(d)
    e = a.bit_length() - b.bit_length()
    if a << max(0, -e) < b << max(0, e):
        e -= 1
    e = max(e, -14)
    v, r = divmod(a << max(0, 10 - e), b << max(0, e - 10))
    u = b << max(0, e - 10)
    if 2 * r > u or (2 * r == u and v % 2):
        v += 1
    mag = (e + 14) * 1024 + v
    assert 0 <= mag < 31744
    return s + mag if mag else 0


def ratio(c, x, y, scale):
    a = b = 0
    for (i, j, k), v in c:
        h = v * x**i * y**j * scale ** (4 - i - j)
        if k:
            b += h
        else:
            a -= h
    assert b
    return a, b


def table():
    config = json.loads(Path("half.json").read_text())
    points = config["clique"]
    assert len(points) == 4
    rows = {}
    keys = set()
    for c in library():
        row = tuple(half(*ratio(c, x, y, 64)) for x, y in points)
        a, b = ratio(c, 997, 293, 1)
        g = math.gcd(a, b) * (1 if b > 0 else -1)
        keys.add((a // g, b // g))
        rows[encoded(c)] = row
    assert len(rows) == len(keys) == 68112
    return rows


pairs = list(itertools.combinations(range(4), 2))


def make_index(rows):
    index = {(i, j): {(r[i], r[j]): c for c, r in rows.items()} for i, j in pairs}
    assert all(len(d) == len(rows) for d in index.values())
    return index


def decode(r, index, rows):
    # Allow at most one substitution. Exact triple implies uniqueness even if one reply is faulty.
    c = index[0, 1].get(r[:2])
    if c and rows[c][2] == r[2]:
        return c, 3
    for i, j in pairs:
        c = index[i, j].get((r[i], r[j]))
        if c and sum(x != y for x, y in zip(r, rows[c])) <= 1:
            return c, 4
    return None, 4


def main():
    rows = table()
    index = make_index(rows)
    cards = [len(set(t)) for t in zip(*rows.values())]
    assert max(cards) < len(rows)
    cases = 0
    for c, r in rows.items():
        assert decode(r, index, rows) == (c, 3)
        for k in range(4):
            q = r[:k] + (r[k] ^ 1,) + r[k + 1 :]
            assert decode(q, index, rows) == (c, 3 if k == 3 else 4)
            cases += 1
    seen = {}
    for c, r in rows.items():
        if r[0] in seen:
            b = seen[r[0]]
            s = rows[b]
            planted = s[:3] + r[3:]
            assert (
                sum(x != y for x, y in zip(planted, r)) == 2
                and decode(planted, index, rows)[0] == b
            )
            break
        seen[r[0]] = c
    else:
        raise AssertionError
    receipt = dict(
        programs=len(rows),
        cards=cards,
        pair_counts=[len(v) for v in index.values()],
        one_fault_checked=cases,
        two_fault_miscorrection=[c.hex(), b.hex(), r, s, planted],
        distance=3,
    )
    assert len(rows) == 68112 and cases == 272448
    print(receipt)


if __name__ == "__main__":
    main()
