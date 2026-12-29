"""Delete an entire common suffix. Check whether event identity survives the archive."""
from edits import *
from blind import extract,decode_all
import numpy as np
@torch.inference_mode()
def trial(seed,idx,data,centers,widths):
    m=load(seed)
    a,g=data[idx]
    # Branch on the first write, then append T identical writes. No source label enters the decoder.
    ids=torch.tensor([18,25])[:,None]
    state=bind(m,ids)
    def advance(st,x):
        key=m.emb(x//10+256)+m.emb(x%10+263)
        return m.blocks[0].save(torch.nn.functional.normalize(key,dim=-1,eps=1e-8),st)
    def taps(S):return S[0].flatten(1)[:,[0,6]].double().numpy()
    def event(previous,current):
        y=(taps(current)-g*previous).astype(np.float16).astype(np.float64)
        hit=(abs(y[:,None,:]-centers)<=widths).all(2)
        assert np.all(hit.sum(1)==1)
        return hit.argmax(1)
    first=event(0,state)
    assert np.array_equal(first,idx*70+ids[:,0].numpy())
    recovered=bind(m,torch.tensor(first%70)[:,None])
    assert torch.equal(state[0],recovered[0]) and not torch.equal(state[0][0],state[0][1])
    target=state[0].clone()
    # Row 0 has no omissions; row i records deleting just suffix position i.
    # Since suffix writes are all identical, every such deletion equals the previous endpoint.
    x=torch.full((2,1),16,dtype=torch.long)
    absent=bind(m,x)
    old_equal=False
    first_collision=None
    rows=[]
    for n in range(1,2049):
        old=state
        state=advance(old,x)
        assert (event(taps(old),state)==idx*70+16).all()
        same=all(torch.equal(t[0],t[1]) for t in state)
        same_absent=all(torch.equal(t[0],t[1]) for t in absent)
        assert same_absent
        archive_equal=same and old_equal
        if archive_equal and first_collision is None:first_collision=n
        if n in (8,32,64,128,256,512,1024,2048):
            # All n suffix deletion effects are identical. Closed geometric sum.
            estimate=state[0].double()+(old[0].double()-state[0].double())*((g**(-n)-1)/(1/g-1))
            rows.append(dict(n=n,same_full_state=same,same_single_archive=archive_equal,
                        max_error=float((target.double()-estimate).abs().max())))
        old_equal=same
        if first_collision is not None:assert archive_equal
    return dict(seed=seed,first_collision=first_collision,records=rows)
if __name__=="__main__":
    data=[extract(s) for s in seeds]
    A,W=decode_all(data,[0,6])
    runs=[trial(s,i,data,A,W) for i,s in enumerate(seeds)]
    for r in runs:print(r["seed"],r["first_collision"],[round(t["max_error"],6) for t in r["records"]])
    Path("horizon.json").write_text(json.dumps(runs,indent=2)+"\n")

