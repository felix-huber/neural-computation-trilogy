"""Reanalyse archived CPU predictions. No fitting, simulation of logits or new examples."""
import ast
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parent.parent / "Final100"
rows = json.loads((root / "scores.json").read_text())
fault = json.loads((root / "fault.json").read_text())
assert __debug__ and len(rows) == len(fault) == 100
grid = {}
for i, (r, f) in enumerate(zip(rows, fault)):
    assert i == f["id"] == r["id"]
    grid[r["mode"], r["seed"], r["mixed"], r["host"]] = i
assert len(grid) == 100


def main_predictions(i):
    with ZipFile(root / "pred" / f"{i}.npz") as archive:
        raw = archive.read("main.npy")
    assert raw[:8] == b"\x93NUMPY\x01\x00"
    offset = 10 + int.from_bytes(raw[8:10], "little")
    assert ast.literal_eval(raw[10:offset].decode()) == {
        "descr": "|u1", "fortran_order": False, "shape": (4, 1024, 7)}
    data = raw[offset:]
    assert len(data) == 4 * 1024 * 7 and max(data) < 10
    return [[data[j:j+7] for j in range(p, p+7168, 7)] for p in range(0, len(data), 7168)]


pred = [main_predictions(i) for i in range(100)]
# Recover the shared target from a checkpoint scored perfect by the archive.
# This tests internal consistency and cannot detect an incorrect shared grader.
anchors = [i for i, r in enumerate(rows) if r["main"][1] == 512]
truth = pred[anchors[0]][1]
assert all(a != b for a, b in zip(b"".join(truth[:512]), b"".join(truth[512:])))
assert all(pred[i][1] == truth for i in anchors)
paired = []
for r, model in zip(rows, pred):
    good = [[x == y for x, y in zip(outputs, truth)] for outputs in model]
    paired.append([[a and b for a, b in zip(g[:512], g[512:])] for g in good])
    assert list(map(sum, good)) == r["individual"]
    assert list(map(sum, paired[-1])) == r["main"]

experiments = []
def add(question, n, results):
    experiments.append(dict(id=f"N{len(experiments)+1:02}", question=question, n=n, results=results))


def contrast(a, b):
    return dict(both=sum(x and y for x, y in zip(a, b)),
                lost=sum(x and not y for x, y in zip(a, b)),
                gained=sum(y and not x for x, y in zip(a, b)),
                neither=sum(not x and not y for x, y in zip(a, b)))


def compare(matches):
    a, b = [], []
    for (i, p), (j, q) in matches:
        a.extend(paired[i][p])
        b.extend(paired[j][q])
    return contrast(a, b)


ids = range(100)
add("Which complete pairs does each additional pass fix or spoil?", 51200,
    {f"{p+1}_to_{p+2}":compare([((i,p),(i,p+1)) for i in ids]) for p in range(3)})
add("Which complete pairs change success with matched host filtering at pass two?", 25600,
    compare([((i,1),(grid[m,s,d,1],1)) for (m,s,d,h),i in grid.items() if not h]))
add("How does matched mixed-depth training change full-pair success at passes one and two?", 25600,
    {str(p+1): compare([((i,p),(grid[m,s,1,h],p)) for (m,s,d,h),i in grid.items() if not d])
     for p in (0,1)})
same = Counter()
for model in pred:
    for a,b,c,d,y in zip(*model,truth):
        if a == b:
            same[("correct" if a == y else "wrong") + ("_stable" if a == c == d else "_changed")] += 1
            same["final_differs"] += int(d != a)
            same["accepted"] += 1
add("If passes one and two agree on all seven digits of a complete bank, can they be wrong?", 102400, same)

def leak_group(shift):
    group = [r for r in rows if ("shift" in r["mode"]) == shift]
    return dict(models=len(group), mask_only_nonzero=sum(r["leaks"][1][1] > 0 for r in group),
                mask_only_nonzero_and_native_perfect=sum(r["leaks"][1][1] > 0 and r["main"][1] == 512 for r in group),
                masked_and_zeroed_nonzero=sum(r["leaks"][2][1] > 0 for r in group))
add("Do pass-two mask-only hidden-state differences coexist with perfect native pair scores?", 100,
    dict(shifted=leak_group(True), unshifted=leak_group(False)))

def branches(subset, p):
    both, rb, rel = [sum(fault[i][key][p] for i in subset) for key in ("partial","rollback","release")]
    result = dict(both=both, rollback_only=rb-both, release_only=rel-both, neither=512*len(subset)-rb-rel+both)
    assert min(result.values()) >= 0
    return result
add("On partial writes at pass two, which side of each pair survives?", 51200, branches(ids,1))
add("Does hiding one bank change which partial branch fails as depth increases?", 51200,
    {f"host{h}":[branches([i for i in ids if rows[i]["host"] == h],p) for p in range(4)] for h in (0,1)})

# Exact count over all address strings under independent uniform writes.
# Erasing the base on RELEASE hides 7-j independent uniform digits given j covered keys.
ways = [1] + [0]*7
for step in range(7):
    ways = [0] + [j*ways[j] + (8-j)*ways[j-1] for j in range(1,8)]
assert sum(ways) == 7**7
add("What population ceiling does deleting the old bank impose on exact partial release?", sum(ways),
    dict(address_strings_by_keys_covered=ways, optimal_expected_success=sum(w*10**j for j,w in enumerate(ways))/(7**7*10**7),
         worst_case_hidden_digits=6, worst_case_required_extra_bits=(10**6-1).bit_length()))

def errors(group):
    return dict(correct=sum(x==y for x,y in group), wrong=sum(x!=y for x,y in group))
votes = {}
for h in (0,1):
    for d in (0,1):
        for m in sorted(set(r["mode"] for r in rows)):
            panel = [pred[i][1] for (mode,seed,mixed,host),i in grid.items() if (mode,mixed,host)==(m,d,h)]
            assert len(panel)==5
            for j,answers in enumerate(zip(*panel)):
                a, count = Counter(answers).most_common(1)[0]
                votes.setdefault(count,[]).append((a,truth[j]))
add("What errors survive cross-seed whole-answer plurality at pass two, breaking ties in model ID order?", 20480,
    {str(k):errors(votes.get(k,[])) for k in range(1,6)})

def transitions(records):
    return dict(exact=sum(x[0] for x in records),wrong=sum(x[1] for x in records),
                refused=sum(x[2] for x in records),extra_queries=sum(x[3] for x in records))
add("With two planted digit faults, how does saving parity before versus after corruption affect recovery?",25600,
    {key:transitions([f["two"][key] for f in fault]) for key in ("exact2","late")})
print(json.dumps(dict(experiments=experiments, reference_anchors=len(anchors),
    scope="Post hoc reanalysis of archived Final100 measurements. Models reuse panels. N08 is an exact population calculation. N10 repeats the same 256 planted controls across 100 models."),indent=2,sort_keys=True))
