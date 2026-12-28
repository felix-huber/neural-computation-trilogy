"""Independent decision-tree check for positional deletions after the reset."""

from functools import cache
from itertools import combinations, permutations
from math import comb, perm

assert __debug__


def costs(n):
    seats = range(n)
    pairs = list(combinations(seats, 2))
    records = list(permutations(seats, 2))
    masks = [(x,) for x in seats] + pairs

    def reply(state, deleted):
        p, q = state
        return 1 if p not in deleted else 2 if q not in deleted else 3

    fixed = [d for d in pairs if d[0] // 2 != d[1] // 2]
    signatures = {tuple(reply(s, d) for d in fixed) for s in records}
    assert len(signatures) == n * (n - 1)
    assert len(fixed) == comb(n, 2) - n // 2
    for p in seats:
        for i, j in combinations([q for q in seats if q != p], 2):
            assert [d for d in masks if reply((p, i), d) != reply((p, j), d)] == sorted(
                [tuple(sorted((p, i))), tuple(sorted((p, j)))]
            )
    divisions = [
        tuple(
            sum(1 << j for j, s in enumerate(records) if reply(s, d) == r)
            for r in (1, 2, 3)
        )
        for d in masks
    ]

    @cache
    def possible(states, depth):
        size = states.bit_count()
        if size <= 1:
            return True
        if size > 3**depth:
            return False
        options = set()
        for division in divisions:
            parts = tuple(
                sorted(
                    (v & states for v in division if v & states),
                    key=int.bit_count,
                    reverse=True,
                )
            )
            if len(parts) > 1:
                options.add(parts)
        return any(
            all(possible(t, depth - 1) for t in split)
            for split in sorted(options, key=lambda o: o[0].bit_count())
        )

    full = (1 << len(records)) - 1
    optimum = next(depth for depth in range(n * 2) if possible(full, depth))
    assert optimum == n + n // 2 - 2
    print("n", n, "fixed", len(fixed), "adaptive", optimum, flush=True)


def all_budgets(n):
    """Compare every response partition with the ordered record, without SGD."""
    masks = sorted(range((1 << n) - 1), key=int.bit_count)
    ends = [sum(d.bit_count() <= k for d in masks) for k in range(n)]
    histories = list(permutations(range(n)))
    forward = [{} for _ in range(n)]
    backward = [{} for _ in range(n)]
    for history in histories:
        # history[position] is its zero-based threshold rank.
        order = tuple(map(history.index, range(n)))
        replies = bytearray([n + 1]) * len(masks)
        for j, mask in enumerate(masks):
            for position, rank in enumerate(history):
                if not mask & (1 << position):
                    replies[j] = min(replies[j], rank + 1)
        for k, end in enumerate(ends):
            record, profile = order[:k], bytes(replies[:end])
            assert forward[k].setdefault(record, profile) == profile
            assert backward[k].setdefault(profile, record) == record
    counts = [len(t) for t in backward]
    assert counts == [perm(n, k) for k in range(n)]
    print("All nonempty survivor sets", len(masks) * len(histories), "classes", counts)


for n in range(4, 9):
    costs(n)
all_budgets(8)
