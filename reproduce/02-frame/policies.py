"""Five seven-symbol packets distinguish all policies with a known dictionary."""

from itertools import product

assert __debug__
K = range(7)
U = range(70)


def challenge():
    jobs = [(k, [1, 8]) for k in K] + [(k, [8, 1]) for k in K]
    groups = [jobs[i : i + 3] for i in range(0, len(jobs), 3)]
    result = []
    for group in groups:
        packet = [k * 10 + d for k, t in group for d in t]
        packet.extend(k * 10 + 4 for k in K if k not in dict(group))
        result.append(packet[:7])
    return result


def infer(candidate, ask):
    inv = [candidate.index(x) for x in U]
    observed = [[] for k in K]
    for row in challenge():
        results = ask([inv[e] for e in row])
        for k in K:
            if sum(v // 10 == k for v in row) > 1:
                observed[k].append(results[k])
    return [[(1, 8), (8, 1), (1, 1), (8, 8)].index(tuple(row)) for row in observed]


def reply(packet):
    assert len(packet) == 7
    out = []
    for k in K:
        ds = [d for key, d in map(lambda a: divmod(a, 10), packet) if key == k]
        out.append((ds[0], ds[-1], min(ds), max(ds))[law[k]] if ds else None)
    return out


assert len(challenge()) == 5
codes = set()
for law in product(range(4), repeat=7):
    assert tuple(infer(list(U), reply)) == law
    codes.add(tuple(tuple(reply(p)) for p in challenge()))
assert len(codes) == 16384
print(len(codes), "policies distinguished by", challenge())
