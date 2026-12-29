"""Exhaustive shared wiring under a specified interval certificate. CPU only."""
from train import seeds, torch, Model
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import json

assert __debug__
pairs=np.triu_indices(70,1)

@torch.inference_mode()
def extract(seed):
    m=Model("C")
    m.load_state_dict(torch.load(f"C{seed}.pt",map_location="cpu",weights_only=True))
    m.eval()
    ids=torch.arange(70)
    a=m.bind((ids%10)[:,None].expand(-1,7),(ids//10)[:,None])[0].flatten(1).double().numpy()
    assert a.shape==(70,1024)
    return a,float(m.blocks[0].gamma.sigmoid())

def certify(data,precision):
    a,g=data
    d=32*2**-23
    M=np.abs(a).max(0)
    B=(M*(1+d)+1e-10)/(1-g-d)
    assert (B<65000).all() and g+d<1
    rho=d*(B+M)+1e-10+(1+g)*(2.**(-precision)*B+2**-25)+1e-12
    return np.abs(a[pairs[0]]-a[pairs[1]])>2*rho

def survey(data,prec):
    counts=Counter()
    examples={}
    n=len(data)
    tables=[certify(x,prec) for x in data]
    singles=[int(t.all(0).sum()) for t in tables]
    misses=[[int.from_bytes(b.tobytes(),"little") for b in np.packbits(~t.T,axis=1)] for t in tables]
    for i,j in combinations(range(1024),2):
        mask=sum(1<<k for k,a in enumerate(misses) if not a[i]&a[j])
        counts[mask]+=1
        examples.setdefault(mask,[i,j])
    assert sum(counts.values())==523776
    # Second implementation, including a concrete failed constraint per omitted seed.
    losses={}
    for mask,(i,j) in examples.items():
        losses[mask]=[int((~(t[:,i]|t[:,j])).sum()) for t in tables]
        assert mask==sum(1<<k for k,v in enumerate(losses[mask]) if v==0)
    full=(1<<n)-1
    covers={s:sum(c for m,c in counts.items() if m&s==s) for s in range(full+1)}
    edges=[s for s in covers if not covers[s] and all(covers[s^(1<<k)] for k in range(n) if s>>k&1)]
    # Optimal menu and cost with arbitrary pre-cut binary questions.
    best={0:[]}
    for size in range(1,n+1):
        for s in [s for s in covers if s.bit_count()==size]:
            choices=[[m]+best[s&~m] for m in examples if m&s and s&~m in best]
            if choices:best[s]=min(choices,key=len)
    # Verify the obstruction characterization on all 32 subsets.
    assert all(bool(covers[s])==all(e&s!=e for e in edges) for s in covers)
    print(prec,singles,dict(counts),edges,best.get(full),flush=True)
    return dict(single_counts=singles,exact_masks=dict(counts),examples=examples,
                missing_comparisons=losses,cover_counts=covers,minimal_obstructions=edges,
                optimal_menu_masks=best.get(full),menus=best)

if __name__=="__main__":
    data=[extract(s) for s in seeds]
    out=dict(torch=str(torch.__version__),numpy=np.__version__,seeds=seeds,
             gamma=[g for _,g in data],surveys={p:survey(data,p) for p in (11,10,12,13,14)})
    Path("experiment.json").write_text(json.dumps(out,indent=2)+"\n")

