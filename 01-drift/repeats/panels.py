"""Read the five-arm numerical replay."""
from pathlib import Path
import json
from statistics import median
import sys
root=Path(__file__).parent
rows=[json.loads(line) for line in (root/("serial.new" if "--fresh" in sys.argv else "serial.jsonl")).read_text().splitlines()]
assert len(rows)==len({r["id"] for r in rows})==42
expected={"g":(2.418,1.711,1.000,33,12,32,12),"j":(2.311,1.711,1.011,34,10,34,10),
          "s":(1.145,1.055,1.012,33,6,25,4),"c":(.672,.770,.974,6,1,8,1)}
for r in rows:
    for arm in "mjgcs":
        t,steps,first=r[arm]
        assert 1<=first<=t<=65536 and len(steps)==len(r["m"][1]) and 1<=min(steps)<=max(steps)<=16384
for arm,target in expected.items():
    def ratios(index):
        return [r[arm][index]/r["m"][index] for r in rows]
    repeat=[min(r[arm][1])/min(r["m"][1]) for r in rows]
    def summary(xs):
        return sum(x>1 for x in xs),sum(x>1 and y<1 for x,y in zip(xs,repeat))
    result=(*(round(median(v),3) for v in (ratios(0),ratios(2),repeat)),*summary(ratios(0)),*summary(ratios(2)))
    assert result==target,(arm,result,target)
def flips(i):
    return {r["id"] for r in rows if r["g"][i]>r["m"][i] and min(r["g"][1])<min(r["m"][1])}
assert flips(0)==flips(2)
assert all(r["id"].startswith("deltaproduct") for r in rows if r["id"] in flips(0) and 10*min(r["g"][1])<=9*min(r["m"][1]))
print(len(rows),"rows")
for key in "jgcs":
    for index in (0,2):
        random=[s[key][index]/s["m"][index] for s in rows]
        repeat=[min(s[key][1])/min(s["m"][1]) for s in rows]
        gains=[y for x,y in zip(random,repeat) if x>1 and y<1]
        print(key,"T95" if index==0 else "first",*[round(v,5) for v in [median(random),min(random),max(random),median(repeat),min(repeat),max(repeat)]],"random gains",sum(x>1 for x in random),"reversals",len(gains),"reversal med",round(median(gains),5) if gains else "-","loss10",sum(x<=.90 for x in gains),"censored",sum(s[key][index]>65536 for s in rows))
    print("repeat cap",sum(max(s[key][1])>16384 for s in rows))
for arch in ("deltaproduct","path","spin"):
    d=[s for s in rows if s["id"].startswith(arch)]
    print(arch,len(d),sum(s["g"][0]>s["m"][0] for s in d),sum(s["g"][0]>s["m"][0] and min(s["g"][1])<min(s["m"][1]) for s in d))
print("ratios",sorted(round(min(s["g"][1])/min(s["m"][1]),5) for s in rows if s["g"][0]>s["m"][0] and min(s["g"][1])<min(s["m"][1])))
