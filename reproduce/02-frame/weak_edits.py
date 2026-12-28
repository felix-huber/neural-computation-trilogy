"""Compare exact partitions, independent replay versus Paper II's record."""

from itertools import product, combinations
from codec import compact, Codec

assert __debug__


def run(n, k, d):
    q = 2
    A = tuple(range(q * d))
    xs = tuple(product(A, repeat=n))
    drops = [set(ps) for j in range(k + 1) for ps in combinations(range(n), j)]
    singles = [(D, i) for D in drops if len(D) < k for i in range(n) if i not in D]
    full = [
        dict(zip(sorted(D), w))
        for D in drops
        for w in product((-1,) + A, repeat=len(D))
    ]

    def outcome(h, D, change=-1, tau=None):
        out = [d, d]
        for j, t in enumerate(h):
            if j in D:
                continue
            a, b = divmod(t, d)
            out[a] = tau[b] if j == change else b
        return out[0] * (d + 1) + out[1]

    def unrestricted(h):
        # independent backward read, each substitution may change the cell
        res = bytearray()
        for e in full:
            out = [d, d]
            for j in range(n - 1, -1, -1):
                t = e.get(j, h[j])
                if t >= 0 and out[t // d] == d:
                    out[t // d] = t % d
            res.append(out[0] * (d + 1) + out[1])
        return bytes(res)

    def partition(sequence):
        ids = {}
        return [ids.setdefault(key, len(ids)) for key in sequence]

    rec = partition(compact(h, q, d, k) for h in xs)
    assert rec == partition(unrestricted(h) for h in xs)
    assert len(set(rec)) == Codec(n, q, d, k).size
    base = [bytes(outcome(h, D) for D in drops) for h in xs]
    print(
        "n k q d",
        n,
        k,
        q,
        d,
        "histories",
        len(xs),
        "full edit lists",
        len(full),
        "deletion profiles",
        len(set(base)),
        "full profiles",
        len(set(rec)),
    )
    for tau in product(range(d), repeat=d):
        restricted = partition(
            b + bytes(outcome(h, D, i, tau) for D, i in singles)
            for h, b in zip(xs, base)
        )
        fixed = [i for i in range(d) if i == tau[i]]
        assert (rec == restricted) == (not fixed)
        if fixed:
            a = fixed[0]
            b = a + d
            h = (a, b) * k + (a, b)
            g = (a, b) * k + (b, a)
            j, l = xs.index(h), xs.index(g)
            assert restricted[j] == restricted[l] and rec[j] != rec[l]
        if d == 2:
            print(
                "  map",
                tau,
                "classes",
                len(set(restricted)),
                "exact partition equality",
                rec == restricted,
            )
    print("checked every digit map", d**d)


for n, k, d in [(4, 1, 2), (6, 2, 2), (4, 1, 3)]:
    run(n, k, d)
width = Codec(2**20, 7, 10, 4).bits
assert width == 573
print("n=2^20 q=7 d=10 k=4 width", width)
