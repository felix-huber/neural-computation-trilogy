"""Same 12 write events for every reader. Exhaust edits with two fixed context writes."""
from train import Model, torch, seeds
from itertools import combinations
from pathlib import Path
import json
assert __debug__
def load(seed):
    m=Model("C")
    m.load_state_dict(torch.load(f"C{seed}.pt",weights_only=True,map_location="cpu"))
    return m.cpu().eval()
def bind(m,ids):
    x=m.emb(ids//10+256)+m.emb(ids%10+263)
    return m.blocks[0].save(torch.nn.functional.normalize(x,dim=-1,eps=1e-8))
def output(m,state):
    return m.probe(state,torch.arange(7).expand(len(state[0]),7))
def expand(state,b):
    return tuple(s.expand(b,*s.shape[1:]) for s in state)
def different(a,b):
    return int((a.argmax(-1)!=b.argmax(-1)).any(-1).sum())
@torch.inference_mode()
def run(seed):
    m=load(seed)
    n=12
    sequence=torch.randperm(70,generator=torch.Generator().manual_seed(seed+481))[:n+2]
    ids=sequence[2:]
    def replay(batch):
        return bind(m,torch.cat([sequence[:2].expand(len(batch),2),batch],dim=1))
    g=float(m.blocks[0].gamma.sigmoid())
    # Calibration. One reference and n delete-one runs.
    base=replay(ids[None,:])
    positions=torch.arange(n).expand(n,n)
    leave=replay(ids[positions[~torch.eye(n,dtype=torch.bool)].reshape(n,n-1)])
    D=leave[0].double().flatten(1)-base[0].double().flatten(1)
    f=output(m,base)
    fd=output(m,leave)-f
    # The slot stream is retained separately, one key and one value per event.
    _,K,V=bind(m,sequence[:,None])
    K,V=K.squeeze(2),V.squeeze(2)
    result=[]
    for k in range(n,-1,-1):
        kept=torch.tensor(list(combinations(range(n),k)),dtype=torch.long)
        b=len(kept)
        erase=torch.ones((b,n),dtype=torch.float64).scatter_(1,kept,0.)
        # Count deletions strictly later than each event.
        later=erase.sum(1,keepdim=True)-erase.cumsum(1)
        w=erase*(g**(-later))
        pred=(base[0].double().flatten(1)+w@D).float().view(b,4,16,16)
        raw=(base[0].double().flatten(1)+erase@D).float().view_as(pred)
        indices=torch.cat([torch.arange(2).expand(b,2),kept+2],dim=1)[:,-8:]
        slots=(K[indices].transpose(1,2),V[indices].transpose(1,2))
        predicted=output(m,(pred,*slots))
        # Independent actual subsequence call. Never feeds reconstruction.
        ref=replay(ids[kept])
        y=output(m,ref)
        additive=output(m,(raw,*slots))
        stale=output(m,(pred,*expand(base,b)[1:]))
        without=output(m,(torch.zeros_like(pred),*slots))
        linear=f+(w@fd.double().flatten(1)).reshape_as(y)
        result.append(dict(deleted=n-k,cases=b,compiled_wrong=different(predicted,y),
                       additive_wrong=different(additive,y),stale_wrong=different(stale,y),
                       zero_matrix_wrong=different(without,y),logit_wrong=different(linear,y),
                       matrix_max=float((pred-ref[0]).abs().max()),logit_max=float((predicted-y).abs().max()),
                       raw_max=float((raw-ref[0]).abs().max())))
    return dict(seed=seed,ids_with_context=sequence.tolist(),g=g,results=result)

if __name__=="__main__":
    runs=[run(s) for s in seeds]
    rows=[r for s in runs for r in s["results"] if r["deleted"]>=2]
    totals={k:(max if k.endswith("max") else sum)(r[k] for r in rows) for k in rows[0] if k!="deleted"}
    print(totals)
    Path("edits.json").write_text(json.dumps(dict(runs=runs,held_combinations=totals),indent=2)+"\n")

