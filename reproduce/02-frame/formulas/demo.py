"""Recover a program from FP16 responses without importing any neural runtime."""

import json, sys, struct, math
from pathlib import Path
from fractions import Fraction as Q
from certificate import library, encoded, ratio, half


def fp16(bits):
    return struct.unpack(">e", struct.pack(">H", bits))[0]


def query(c, p):
    return half(*ratio(c, *p, 64))


def recover(samples, pairs):
    if len(samples) not in (2, 4):
        raise ValueError("supply two clean replies or four with one substitution")
    tolerance = int(len(samples) == 4)
    for c in library():
        misses = 0
        for p, a in zip(pairs, samples):
            if query(c, p) != a:
                misses += 1
                if misses > tolerance:
                    break
        else:
            return c


def main():
    points = json.loads(Path("half.json").read_text())["clique"]

    def instrument(x, y):
        return 2 * x * y / (x + y)

    expected = [instrument(Q(x, 64), Q(y, 64)) for x, y in points]
    replies = [half(v.numerator, v.denominator) for v in expected]
    replies[1] = half(-11, 1)
    if len(sys.argv) > 1:
        replies = [int(s, 16) for s in sys.argv[1:]]
    print("ordered inputs, divided by 64", points[: len(replies)])
    print("binary16 measurements", list(map(fp16, replies)))
    c = recover(replies, points)
    if c is None:
        print("outside correction radius")
        return
    print("operator", encoded(c).hex(), c)
    print(
        "mismatched positions",
        [j for j, (p, v) in enumerate(zip(points, replies)) if query(c, p) != v],
    )
    if len(sys.argv) == 1:
        assert all(
            Q(*ratio(c, x, y, 1)) == instrument(Q(x), Q(y))
            for x in range(1, 101)
            for y in range(1, 101)
        )
        print("10000 fresh evaluations agree")

        # A family violation can match every probe while giving a different answer elsewhere.
        def other(x, y):
            return instrument(x, y) + math.prod(x - Q(p[0], 64) for p in points)

        assert all(
            other(Q(x, 64), Q(y, 64)) == z for (x, y), z in zip(points, expected)
        )
        assert other(Q(3), Q(2)) != instrument(Q(3), Q(2))
        print("outside-family counterexample confirmed")


if __name__ == "__main__":
    main()
