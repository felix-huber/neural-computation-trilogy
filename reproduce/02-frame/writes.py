"""Slow forward reference has no access to the codec. Every edit refers to the same original history."""

from codec import compact, answer, Codec
from itertools import product, combinations
from random import Random
from pathlib import Path
import json

assert __debug__


def replay(xs, e, q, d):
    v = [None] * q
    for i, x in enumerate(xs):
        y = e.get(i, x)
        if y is not None:
            v[y // d] = y % d
    return tuple(v)


def exhaustive(n, q, d, k):
    c = Codec(n, q, d, k)
    changes = [
        dict(zip(p, w))
        for i in range(k + 1)
        for p in combinations(range(n), i)
        for w in product([None, *range(q * d)], repeat=i)
    ]
    unique = {}
    codes = set()
    for xs in product(range(q * d), repeat=n):
        row = compact(xs, q, d, k)
        b = c.encode(row)
        back = c.decode(b)
        assert row == back
        values = tuple(replay(xs, e, q, d) for e in changes)
        assert values == tuple(answer(back, e, d) for e in changes)
        assert unique.setdefault(values, b) == b
        codes.add(int.from_bytes(b, "big"))
    assert (
        len(unique) == len(codes) == c.size
        and min(codes) == 0
        and max(codes) == c.size - 1
    )
    return dict(
        n=n,
        q=q,
        d=d,
        k=k,
        histories=(q * d) ** n,
        profiles=len(unique),
        queries=len(changes),
        bits=c.bits,
    )


def examples():
    # Identical last two digits per key, different order across keys.
    xs, ys = (0, 10, 0, 10), (0, 10, 10, 0)
    assert replay(xs, {}, 2, 10) == replay(ys, {}, 2, 10)
    assert all(
        replay(xs, {i: None}, 2, 10) == replay(ys, {i: None}, 2, 10) for i in range(4)
    )
    assert replay(xs, {2: 1}, 2, 10) != (replay(ys, {2: 1}, 2, 10))
    return dict(
        x=list(xs), y=list(ys), edit=[2, 1], after=[list(replay(h, {2: 1}, 2, 10)) for h in (xs, ys)]
    )


def large():
    n, q, d, k = 2**20, 7, 10, 4
    rng = Random(5657)
    c = Codec(n, q, d, k)
    times = sorted(rng.sample(range(n - 5), 36))
    # Place six rare keys, each repeated six times. Everywhere else writes to key zero.
    xs = bytearray(rng.choices(range(10), k=n))
    for j, p in enumerate(times):
        xs[p] = 10 * (1 + j % 6) + rng.randrange(10)
    blob = c.encode(compact(xs, q, d, k))
    back = c.decode(blob)
    probes = [{}]
    for a, t in enumerate(back):
        probes += [
            dict.fromkeys(p for p, b in t[:k]),
            {t[0][0]: 10 * ((a + 1) % q) + 3},
        ]
    for _ in range(12):
        probes.append(
            {p: rng.choice([None, *range(q * d)]) for p in rng.sample(range(n), k)}
        )
    for e in probes:
        assert replay(xs, e, q, d) == answer(back, e, d)
    binary = Path("million.bin")
    assert binary.read_bytes() == blob
    return dict(
        n=n,
        k=k,
        blob_hex=blob.hex(),
        replayed=len(probes),
        bits=c.bits,
        standalone=[str(replay(xs, e, q, d)) for e in ({}, {n - 1: 69})],
    )


if __name__ == "__main__":
    small = [
        exhaustive(*p)
        for p in [
            (1, 2, 2, 1),
            (4, 1, 3, 2),
            (5, 2, 2, 1),
            (6, 2, 2, 2),
            (4, 2, 2, 3),
            (4, 3, 2, 2),
        ]
    ]
    print(small, flush=True)
    table = []
    for k in (1, 2, 4):
        for n in (32, 64, 1024, 32768, 1048576):
            c = Codec(n, 7, 10, k)
            # Round-trip even at the boundary of each combinatorial block.
            for _, _, m, g, a in c.groups:
                for r in [a, a + m * g - 1]:
                    b = r.to_bytes((c.bits + 7) // 8, "big")
                    assert c.encode(c.decode(b)) == b
            table.append(
                dict(k=k, n=n, bits=c.bits, profiles=c.size, blocks=len(c.groups))
            )
            print(k, n, c.bits, len(c.groups), flush=True)
    result = dict(small=small, table=table, example=examples(), large=large())
    print(result["large"])
    path = Path("counts.json")
    assert json.loads(path.read_text()) == result
