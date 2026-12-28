from itertools import permutations, combinations
from math import perm, comb
import torch as t

assert __debug__
t.set_num_threads(1)
t.set_default_dtype(t.float64)
N = 8
S = tuple(range(N))
hist = list(permutations(range(1, N + 1)))
x = t.tensor(hist)
queries = [d for k in range(3) for d in combinations(S, k)]


def execute(w, qs):
    masks = t.tensor([[int(i not in d) for d in qs] for i in S])
    for i in S:
        w = w.detach().requires_grad_()
        loss = 0.5 * ((w - x[:, i, None]).relu() ** 2) * masks[i]
        g = t.autograd.grad(loss.sum(), w)[0]
        w = (w - g).detach()
    return w


def reset(w):
    w.requires_grad_()
    return (w - t.autograd.grad(0.5 * w.square().sum(), w)[0]).detach()


initial = t.full((len(hist), len(queries)), 9.0)
assert not execute(reset(initial.clone()), queries).count_nonzero()
r = execute(initial, queries).tolist()
pairs = list(combinations(S, 2))
idx = {d: i for i, d in enumerate(queries)}
codes = {}
modes = {}
for row, history in zip(r, hist):
    a = history.index(1)
    b = history.index(2)
    assert row == [1 if a not in d else 2 if b not in d else 3 for d in queries]
    assert codes.setdefault((a, b), row) == row
    assert modes.setdefault(tuple(row), (a, b)) == (a, b)
assert len(codes) == len(modes) == 56
print(
    "Histories",
    len(hist),
    "SGD replays per reset condition",
    initial.numel(),
    "classes for k=0,1,2",
    *[len(set(tuple(v[:q]) for v in r)) for q in (1, 9, 37)],
)
fixed = [d for d in pairs if d[0] // 2 != d[1] // 2]
assert len(fixed) == 24


def read(Q):
    return {tuple(w[idx[d]] for d in Q) for w in codes.values()}


assert len(read(fixed)) == 56
for a in S:
    for b, c in combinations([i for i in S if i != a], 2):
        assert {
            frozenset(d) for d in queries if codes[a, b][idx[d]] != codes[a, c][idx[d]]
        } == {frozenset((a, b)), frozenset((a, c))}
print(
    "Fixed queries",
    len(fixed),
    "first-position lower-bound witnesses",
    N * comb(N - 1, 2),
)


def identify(ask):
    for i in range(0, N, 2):
        ans = ask((i, i + 1))
        if ans > 1:
            a = i if ask((i,)) > 1 else i + 1
            if ans == 3:
                return a, 2 * i + 1 - a
            B = [b for b in S if b // 2 != i // 2]
            for b in B[:-1]:
                if ask(tuple(sorted((a, b)))) == 3:
                    return a, b
            return a, B[-1]
    raise AssertionError


depths = []
for row, history in zip(r, hist):
    calls = []

    def ask(d):
        calls.append(d)
        return row[idx[d]]

    a, b = identify(ask)
    assert history[a] == 1 and history[b] == 2
    depths.append(len(calls))
assert max(depths) == 10
print(
    "Adaptive max",
    max(depths),
    "total",
    sum(depths),
    "independent masks per history",
    len(queries),
)
for k in range(N):
    print(
        "k",
        k,
        "required bits",
        (perm(N, k) - 1).bit_length(),
        "distinct records",
        perm(N, k),
    )
