"""Cross-check the intervention panels and the paper's conditional counts."""
from pathlib import Path
import json
from statistics import median
import math

root = Path(__file__).parent


def read(name, count):
    rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
    assert len(rows) == count, name
    return rows


def indexed(rows, key="id"):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result


base = indexed(read("serial.jsonl", 42) + read("transfer.jsonl", 17))
selected = {k for k, v in base.items() if v["g"][0] > v["m"][0] and min(v["g"][1]) < min(v["m"][1])}
cycles = indexed(read("cycle_swap.new", 18))
hybrids = indexed(read("crossover.new", 18), "name")
assert selected == cycles.keys() == hybrids.keys()
for name, record in cycles.items():
    t = record["fp64"]
    assert t[:2] == record["fp32"] == hybrids[name]["repeat"][:2]
    assert all(0 < i <= record["cap"] for i in t)
    assert abs(t[2] - t[1]) <= 3
assert [sum(r["fp64"][i] < r["fp64"][0] for r in cycles.values()) for i in range(2, 6)] == [18, 1, 12, 12]
assert sum(r["fp64"][2] == r["fp64"][1] for r in cycles.values()) == 16
patterns = [(a < t, b < t) for t, _, a, b in (r["repeat"] for r in hybrids.values())]
assert [patterns.count(p) for p in [(True,False),(False,True),(True,True),(False,False)]] == [7,7,3,1]
paired = []
for r in hybrids.values():
    t, _, a, b = r["repeat"]
    u, _, c, d = r["random"]
    paired.append((a < t and c > u, b < t and d > u))
assert [paired.count(p) for p in [(True,False),(False,True),(True,True),(False,False)]] == [5,6,3,4]
print("18 paired interventions verified, joint partition 5/6/3/4")
print("edited minima on cycle boundaries",sum(all(r["fp64"][1]%m == 0 for m in r["orders"]) for r in cycles.values()))
expected = indexed(read("radius.jsonl", 59))
actual = indexed(read("radius.new", 59))
assert actual.keys() == expected.keys() == base.keys()
for name, r in actual.items():
    ref = expected[name]
    assert math.isclose(r["radius"], ref["radius"], rel_tol=1e-8)
    assert all(r[k] == ref[k] for k in ("panel", "base", "edit", "guard"))
    assert 0 < r["guard"][0] <= 65536 and 0 < r["guard"][1] <= 16384
    for key, arm in (("base","m"),("edit","g")):
        assert r[key] == [base[name][arm][0], min(base[name][arm][1])]
for panel, n, med in [("serial",42,1.141), ("transfer",17,1.012)]:
    rows = [r for r in actual.values() if r["panel"] == panel]
    assert len(rows) == n
    assert round(median(r["guard"][0]/r["base"][0] for r in rows), 3) == med
    print(panel, "capped random gains", sum(r["guard"][0]>r["base"][0] for r in rows), "median", med)
assert actual["deltaproduct_2_a5_s17.pt"]["guard"] == [824,849]
