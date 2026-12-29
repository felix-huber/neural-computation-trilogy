"""Verify the repeated-input audit against the paper's development records."""
from pathlib import Path
import json,sys
from statistics import median
from collections import Counter

root=Path(__file__).resolve().parent
repo=root.parent/"what-random-tests-miss"
panel=json.loads((repo/"receipts/paper1_p04_cross_scoring_reconciliation.json").read_text())
base={r["ckpt"]:r["evals"] for r in panel["per_checkpoint_rows"]}
fresh="--fresh" in sys.argv
rows=[json.loads(line) for line in (root/("serial.new" if fresh else "serial.jsonl")).read_text().splitlines()]
scan=json.loads((root/("cycles.new" if fresh else "cycles.json")).read_text())
assert len(rows)==len(base)==42 and set(base)==set(scan)=={r["id"] for r in rows}
assert sum(len(r["m"][1]) for r in rows)==210
for row in rows:
    for arm,source in (("m","before_surgery"),("j","lab_a_label_free"),("g","llgb_guarded_native_label_free")):
        exp=base[row["id"]][source]["first_crossing_95"]
        assert row[arm][0]==exp, (row["id"],arm,exp,row[arm][0])
        assert len(row[arm][1])==len(row["m"][1])
        assert all(1<=n<=16384 for n in row[arm][1])
print("Random horizon replay matched 126/126. Repeated inputs per variant 210.")
def sign(x,y):
    return (y>x)-(y<x)
def counts(arm,metric=min,bits=None):
    keys={"m":"original","j":"joint","g":"guarded"}
    def steps(r,a):
        return r[a][1] if bits is None else scan[r["id"]][keys[a]][bits]
    a=[(r["m"][0],r[arm][0],metric(steps(r,"m")),metric(steps(r,arm))) for r in rows]
    grid=Counter((sign(x,y),sign(t,u)) for x,y,t,u in a)
    smaller=[u/t for x,y,t,u in a if y>x and u<t]
    print(arm,metric.__name__,bits or "serial",dict(grid),"median",median(u/t for x,y,t,u in a),"reversal losses >=10%",sum(r<=.9 for r in smaller))
    return grid
def fixed(v):return v[0]
for arm in ("g","j"):
    matrix=counts(arm)
    assert counts(arm,fixed)[1,-1]==18
    assert matrix[1,-1]==(12 if arm=="g" else 10)
    if arm=="g":
        assert matrix=={(1,1):19,(1,-1):12,(0,-1):1,(0,0):5,(-1,-1):2,(0,1):1,(1,0):2}
    for bits in ("32","64"):
        assert counts(arm,min,bits)==matrix
def reverse(r):
    return r["g"][0]>r["m"][0] and min(r["g"][1])<min(r["m"][1])
subset=[r for r in rows if reverse(r)]
assert {r["id"] for r in subset if all(y<x for x,y in zip(r["m"][1],r["g"][1]))}=={r["id"] for r in subset if 10*min(r["g"][1])<=9*min(r["m"][1])}
assert sum(r["id"].startswith("deltaproduct_2") for r in subset)==9
assert sum(2*min(r["g"][1])<min(r["m"][1]) for r in subset)==0
assert sum(100*min(r["g"][1])<=95*min(r["m"][1]) for r in subset)==5
assert sum(r["g"][1][r["m"][1].index(min(r["m"][1]))]<min(r["m"][1]) for r in subset)==10
assert sum(10*min(r["g"][1])<=9*min(r["m"][1]) for r in subset)==3
assert sum(min(r["g"][1])==min(r["m"][1]) for r in rows)==7
hero=next(r for r in rows if r["id"]=="deltaproduct_2_a5_s17.pt")
assert hero["m"][1:]==[[1443,1539,1290,1293],915]
assert hero["g"][1:]==[[1217,1300,959,853],11169]
cases=[json.loads(line) for line in (root/("subsets.new" if fresh else "subsets.jsonl")).read_text().splitlines()]
assert {r["id"] for r in cases}=={r["id"] for r in subset} and len(cases)==12
assert sum(r["later"]==r["total"] for r in cases)==11
assert all(max(r["x"])<=65536 for r in cases)
assert sum(max(r["x"])<min(r["y"]) for r in cases)==9
other,=[r for r in cases if r["later"]<r["total"]]
assert (other["id"],other["later"],other["total"])==("deltaproduct_2_s5_s17.pt",6295842,10668000)
case=next(r for r in cases if r["id"]==hero["id"])
assert (max(case["x"]),min(case["y"]))==(1257,11169)
print("Matched subsets verified for all 12 reversals.")
transfer=[json.loads(line) for line in (root/("transfer.new" if fresh else "transfer.jsonl")).read_text().splitlines()]
assert len(transfer)==17 and sum(len(r["m"][1]) for r in transfer)==93
assert all(max(r[key][1])<=16384 for r in transfer for key in ("m","g"))
def directions(i):
    return Counter((sign(r["m"][i],r["g"][i]),sign(min(r["m"][1]),min(r["g"][1]))) for r in transfer)
assert directions(0)=={(1,1):6,(1,-1):6,(1,0):2,(-1,0):1,(-1,-1):1,(0,0):1}
assert {r["id"] for r in transfer if reverse(r)} == {r["id"] for r in transfer if r["g"][2] > r["m"][2] and min(r["g"][1]) < min(r["m"][1])}
assert directions(2)[1,-1]==6 and directions(2)[1,1]==6 and directions(2)[1,0]==1
assert median(min(r["g"][1])/min(r["m"][1]) for r in transfer)==1
extra=[json.loads(line) for line in (root/("extra.new" if fresh else "extra.jsonl")).read_text().splitlines()]
assert {r["id"] for r in extra}=={r["id"] for r in transfer if reverse(r)}
assert len(extra)==6 and sum(r["later"]==r["total"] for r in extra)==5
assert min(r["later"] for r in extra)==184274461
assert {r["id"] for r in transfer if reverse(r) and 10*min(r["g"][1])<=9*min(r["m"][1])}=={"spin_a4_c5_s702"}
print("Transfer panel",directions(0),directions(2))
assert (hero["m"][0],hero["g"][0],min(hero["m"][1]),min(hero["g"][1]),hero["g"][1][2])==(1062,22600,1290,853,959)
print("Opening case",hero)
for a in ("m","j","g"):
    print(a, "weakest repeat median",median(min(r[a][1]) for r in rows))
print("EVERY_GENERATOR_OK")
