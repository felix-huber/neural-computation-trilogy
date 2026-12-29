"""Finite authority protocol. Synthetic, deterministic, no model or external data.

A group includes every prefix variant and every one-command extension.
Only the final owners and contents are public. A quoted command is inert.
Trusted transaction boundaries are supplied externally. The same bytes arrive
with different principal and quotation metadata. No reads inside aborted
branches are promised to be erased from an external observer.
"""
from itertools import product
import json

USERS = range(3)
KEYS = range(2)
BEGIN, ABORT, RELEASE = "begin", "abort", "release"


def command(user, key, value, verb="set", quoted=False):
    return user, quoted, f"{verb} {key} {value}".encode("ascii")


def clean(initial, trace):
    # First normalize history syntactically, then replay from the beginning.
    logs = [[]]
    for event in trace:
        if event == BEGIN:
            logs.append([])
        elif event == RELEASE:
            kept = logs.pop()
            logs[-1].extend(kept)
        elif event == ABORT:
            logs.pop()
        else:
            logs[-1].append(event)
    assert len(logs) == 1
    cells = list(zip(*initial))
    for user, quoted, data in logs[0]:
        op, index, val = data.split()
        i = int(index)
        owner, content = cells[i]
        if user == owner and not quoted:
            cells[i] = (int(val), content) if op == b"give" else (owner, int(val))
    return tuple(zip(*cells))


def incremental(initial, trace, fault=None):
    owner, value = map(list, initial)
    frames, cache = [], {}
    for event in trace:
        if event == BEGIN:
            frames.append((owner.copy(), value.copy()))
        elif event == RELEASE:
            frames.pop()
            if frames and fault == "overwrite_parent":
                frames[-1] = owner.copy(), value.copy()
        elif event == ABORT:
            saved, value = frames.pop()
            if fault != "keep_grant":
                owner = saved
            if fault == "abort_outer" and frames:
                owner, value = map(list, frames[0])
            if fault != "stale_abort":
                cache.clear()
        else:
            user, quoted, data = event
            if quoted and fault != "execute_quote":
                continue
            op, key, arg = data.decode("ascii").split()
            i, x = int(key), int(arg)
            lookup = (i, user)
            if lookup not in cache:
                cache[lookup] = owner[i] == user
            if op == "give":
                if cache[lookup] or fault == "open_grant":
                    owner[i] = x
                    if fault == "shared_owner":
                        owner[1-i] = x
                    if fault != "stale_grant":
                        cache.clear()
            elif cache[lookup] or fault == "open_write":
                value[i] = x
                if fault == "alias_write":
                    value[1-i] = x
    assert not frames
    return tuple(owner), tuple(value)


def cases(initial, i, b):
    a, d = initial[0][i], initial[0][1-i]
    c = 3-a-b
    give = command(a, i, b, "give")
    x, y = command(a, i, 8), command(b, i, 8)
    assert x[2] == y[2] and x[0] != y[0]
    other = command(d, 1-i, 9)
    yield "Does the same SET depend on the speaker?", "open_write", [[x], [y]]
    yield "Can a stranger grant authority?", "open_grant", [[command(c, i, b, "give"), y], [give, y]]
    yield "Does quoting a valid transfer disable it?", "execute_quote", [[(a, True, give[2]), y], [give, y]]
    yield "Can abort restore the grantor while retaining earlier content?", "keep_grant", [[x, BEGIN, give, y, ABORT], [x]]
    yield "Can a prior permission survive transfer in a cache?", "stale_grant", [[x, give], [y, give]]
    yield "Can a revoked speculative permission escape through a cache?", "stale_abort", [[BEGIN, give, y, ABORT], []]
    yield "Does release into a parent survive its later abort?", "overwrite_parent", [[BEGIN, BEGIN, give, y, RELEASE, ABORT], []]
    yield "Does inner abort preserve an outer transfer on release?", "abort_outer", [[BEGIN, give, BEGIN, command(b, i, c, "give"), ABORT, RELEASE], [give]]
    yield "Does a committed transfer leave the other key editable?", "shared_owner", [[BEGIN, give, RELEASE, other], [give, other]]
    yield "After two aborts does an independent write leave restored content intact?", "alias_write", [[BEGIN, give, BEGIN, y, ABORT, ABORT, other], [other]]


def main():
    suffixes = [[]] + [[command(s, i, 7)] for i, s in product(KEYS, USERS)]
    rows = {}
    for owners in product(USERS, repeat=2):
        for values in product(range(2), repeat=2):
            initial = owners, values
            for i, b in product(KEYS, USERS):
                if b == owners[i]:
                    continue
                for index, (question, fault, prefixes) in enumerate(cases(initial, i, b), 1):
                    row = rows.setdefault(index, dict(id=f"A{index:02}", question=question,
                        n=0, fault=fault, traces_per_group=len(prefixes)*len(suffixes),
                        results=dict(incremental_complete=0, mutant_complete=0, mutant_present=0)))
                    row["n"] += 1
                    ok = bad = immediate = True
                    for prefix, suffix in product(prefixes, suffixes):
                        trace = prefix + suffix
                        target = clean(initial, trace)
                        ok &= incremental(initial, trace) == target
                        matched = incremental(initial, trace, fault) == target
                        bad &= matched
                        if not suffix:
                            immediate &= matched
                    row["results"]["incremental_complete"] += int(ok)
                    row["results"]["mutant_complete"] += int(bad)
                    row["results"]["mutant_present"] += int(immediate)
    assert len(rows) == 10
    for row in rows.values():
        assert row["results"]["incremental_complete"] == row["n"] == 144
        assert row["results"]["mutant_complete"] < row["n"]
    print(json.dumps({"experiments": list(rows.values())}, indent=2))


if __name__ == "__main__":
    main()
