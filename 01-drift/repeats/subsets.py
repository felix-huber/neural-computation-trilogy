"""Exact fractions of matched-size subsets with later first error, conditional on the 12 reversals."""
import json, math, sys
import numpy as np
from serial import replay,root
from itertools import combinations

def later(before, after, size):
    total=0
    for t in set(before):
        if t>65536:continue
        eligible=sum(x>=t and y>t for x,y in zip(before,after))
        strict=sum(x>t and y>t for x,y in zip(before,after))
        total+=math.comb(eligible,size)-math.comb(strict,size)
    return total

a=[2,2,4,6,9,65537]
b=[1,3,7,5,11,65537]
for k in range(1,len(a)+1):
    assert later(a,b,k)==sum(min(a[i] for i in ix)<min(b[i] for i in ix) for ix in combinations(range(len(a)),k))

transfer="--transfer" in sys.argv
data=np.load(root/("transfer.npz" if transfer else "expanded.npz"),allow_pickle=False)
rows=[json.loads(line) for line in (root/("transfer.jsonl" if transfer else "serial.jsonl")).read_text().splitlines()]
for r in rows:
    if r["m"][0]>=r["g"][0] or min(r["m"][1])<=min(r["g"][1]):continue
    name=r["id"]
    v,w,b,table=[data[name+"_"+k] for k in ("v","w","bias","table")]
    x,y=[replay(data[name+"_"+arm],v,w,b,table,False,seed=2026122599 if transfer else 99991225,all_errors=True) for arm in ("m","g")]
    assert (min(x),min(y))==(r["m"][2],r["g"][2])
    k=len(table)
    # Independent counting by lexicographically first minimizing index.
    by_index=sum(math.comb(sum((z,j)>(t,i) and y[j]>t for j,z in enumerate(x)),k-1)
                 for i,t in enumerate(x) if y[i]>t)
    assert by_index==later(x,y,k)
    print(json.dumps(dict(id=name,size=k,later=later(x,y,k),earlier=later(y,x,k),total=math.comb(len(x),k),x=x,y=y)),flush=True)
