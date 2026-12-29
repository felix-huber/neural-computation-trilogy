from probe import C,different
import json,numpy as np
from pathlib import Path
assert __debug__
points=np.arange(100)
parity=2*(points//10%2)+points%2
bins=[points[parity==i] for i in range(4)]
rng=np.random.default_rng(51589)
def search():
    for step in (8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72,76,80,84,88,92,96,100):
        for trial in range(128):
            p=np.stack([rng.permutation(b) for b in bins],axis=1).ravel()
            v=different[p].cumsum(0)
            if any(v[k-1].min()<k//2 for k in range(7,100,4)):continue
            if v[step-1].min()!=step//2:continue
            if np.min(v[step-1]+v[2])!=step//2+1:continue
            return p,step
p,step=search()
def hist(dist):
    return {str(d):int((dist==d).sum()) for d in np.unique(dist)}
out=dict(order=p.tolist(),step=step,base=hist(different[p[:step]].sum(0)))
out['prefix']={k:hist(different[np.resize(p[:step],k)].sum(0)) for k in range(7,step+4,4)}
out['distinct']={k:hist(different[p[:k]].sum(0)) for k in range(7,100,4)}
assert all(int(min(map(int,h)))==k//2 for v in ['prefix','distinct'] for k,h in out[v].items())
print(step,p[:step],out['base'],out['prefix'])
Path('cycle.json').write_text(json.dumps(out,indent=2))

