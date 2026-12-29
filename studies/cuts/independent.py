import itertools,json
from pathlib import Path
assert __debug__
def profile(a,b,op):
    return tuple(op((a+u)%10,(b+v)%10)%10 for u in range(10) for v in range(10))
import operator
worlds=[profile(a,b,op) for op in [operator.add,operator.sub,operator.mul] for a in range(10) for b in range(10)]
profiles=sorted(set(worlds))
assert len(profiles)==120
pairs=list(itertools.combinations(profiles,2))
from collections import Counter
def distribution(p):
    return Counter(sum(a[i]!=b[i] for i in p) for a,b in pairs)
cycle=json.loads(Path('cycle.json').read_text())
p=cycle['order']
assert sorted(p)==list(range(100)) and len(pairs)==7140
for k in range(7,100,4):
    assert min(distribution(p[:k]))==k//2
for k in (7,8,11):
    h=distribution((p[:8]*2)[:k])
    assert min(h)==k//2 and sum(h.values())==7140
    print(k,dict(sorted(h.items())))
for name,panel in json.loads(Path('panels.json').read_text()).items():
    assert min(distribution(panel))==int(name)
fault=p[:6]
a,b=next((x,y) for x,y in pairs if sum(x[j]!=y[j] for j in fault)<=2)
assert a!=b
assert max(len(set((a[0],a[i],a[j]) for a in profiles)) for i,j in itertools.combinations(range(1,100),2))==118
assert len(set((a[0],a[1],a[10+int(a[0]!=0)]) for a in profiles))==120
cost=0
for a in profiles:
    u,v=0,0
    for step in range(1000):
        u=(u+step+3)%10
        v=(v+step*3+1)%10
        b=tuple(a[10*((x+u)%10)+(y+v)%10] for x in range(10) for y in range(10))
        assert b in profiles
        cost+=1
print('World classes, contiguous-prefix distances, counterexample, 4851 fixed triples, adaptive rule and',cost,'translated behaviors verified')

