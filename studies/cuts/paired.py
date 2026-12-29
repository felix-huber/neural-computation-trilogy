"""Paired execution and agreement checks on the same mixture, reconstructed from seed."""
from pathlib import Path

import branches as b
from block import *
import statistics
assert __debug__
base=json.loads(Path('branches.json').read_text())
val=b.val
@torch.inference_mode()
def check(m,seed):
    ref=base[str(seed)]
    same=bad=0
    for s in val.split(16):
        x=s[:,:-1]
        z=m(x).argmax(-1).flatten()
        ids,w=b.slots(x)
        yes=(w[:,0]>0)&(z==ids[:,0])
        same+=int(yes.sum())
        bad+=int((yes&(z!=s[:,1:].flatten())).sum())
    tt={'C':[],'D':[]}
    for i in range(8):
        out={}
        for arm in ('CD' if i%2==0 else 'DC'):
            start=time.perf_counter()
            if arm=='C':
                pred=torch.cat([b.logits(m,s[:,:-1],arm).argmax(-1).flatten() for s in val.split(16)])
            else:
                pred=torch.cat([b.gated(m,s[:,:-1])[0] for s in val.split(16)])
            tt[arm].append(time.perf_counter()-start)
            out[arm]=pred
        assert torch.equal(out['C'],out['D'])
        assert int((out['C']!=val[:,1:].flatten()).sum())==ref['C']['wrong']
    for x,y in b.histories():
        ids,w=b.slots(x,torch.arange(x.size(0))*x.size(1)+x.size(1)-1)
        assert torch.equal(ids[:,0],y) and bool((w[:,0]>0).all())
    res=dict(times=tt,medians={a:statistics.median(v) for a,v in tt.items()},agreed=same,both_wrong=bad)
    print(seed,res)
    return res
out={s:check(b.fit(s,'C')[0],s) for s in (42,43,44)}
Path('paired.json').write_text(json.dumps(out,indent=2))

