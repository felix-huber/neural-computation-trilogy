"""Independent arithmetic and stopping audit. The readout is shared, the identification code is separate."""
import itertools, json, operator
import numpy as np
from pathlib import Path
assert __debug__
def get(s):
    return json.loads(Path(s+'.json').read_text())
saved=get('sweep')
import repair
repair.data=np.load('formats.npz')
ops=[operator.add,operator.sub,operator.mul]
starts=list(itertools.product(range(3),range(10),range(10)))
def address(start,p):
    i,a,b=start
    u,v=divmod(p,10)
    return 100*i+10*((a+u)%10)+(b+v)%10
def value(q):
    i,r=divmod(q,100)
    return ops[i](*divmod(r,10))%10
# Each ID refers to all 100 edits, never to the current answer alone.
truth=[tuple(value(address(s,p)) for p in range(100)) for s in starts]
C=sorted(set(truth))
panel=get('panels')['5']
assert len(C)==120 and len(panel)==11
assert min(sum(a[p]!=b[p] for p in panel) for a,b in itertools.combinations(C,2))==5
def replay(s,table,plan):
    costs=[(c,0) for c in C]
    first=safe=None
    for j,p in enumerate(plan,1):
        d=table[address(s,p)]
        costs=[(c,r+(c[p]!=d)) for c,r in costs if r+(c[p]!=d)<=2]
        if first is None and len(costs)<=1:
            first=(costs[0][0] if costs else None,j)
        if safe is None and (not costs or min(r for c,r in costs)+len(plan)-j<=2):
            assert len(costs)<=1
            safe=(costs[0][0] if costs else None,j)
    final=costs[0][0] if costs else None
    assert safe[0]==final
    return first,safe,(final,len(plan))
def score(p,y):
    return int(p==y),int(p!=None and p!=y),int(p==None)
out={}
for f in sorted(saved):
    table=repair.decode(f,f).tolist()
    results={k:[0]*4 for k in ('a','stop','safe','11')}
    for s,target in zip(starts,truth):
        P=[0,1,10+int(table[address(s,0)]!=0)]
        a=[c for c in C if all(c[p]==table[address(s,p)] for p in P)]
        assert len(a)<=1
        for key,(c,cost) in zip(results,[(a[0] if a else None,3),*replay(s,table,panel)]):
            for i,n in enumerate((*score(c,target),cost)): results[key][i]+=n
    for k in ['a','stop','11']:
        ref=saved[f][k]
        assert results[k]==[ref[l] for l in ['correct','wrong','refuse']]+[ref['calls']*(1 if k=='stop' else 300)]
    out[f]=results
totals={k:np.sum([r[k] for r in out.values()],0).tolist() for k in results}
assert len(out)==16 and totals['safe'][:3]==totals['11'][:3]==[3483,0,1317]
assert totals['stop'][1]==327
print(totals, out['0000'])
for seed,flips in zip(['42','43','44'],[3,2,0]):
    a=get('guard')[seed]
    assert a['radius_test']>a['radius_train'] and a['errors']==get('three')[seed]['affine']['flips']==flips
    assert a['final_flips']==0 and a['median_guard']>a['median_native']
assert get('exit')['agreement']==1000 and get('handoff')['1']['last']==0 and get('handoff')['23']['last']==192
Path('audit.json').write_text(json.dumps(dict(totals=totals,formats=out),indent=2))

