"""Paired CPU replay with float32 serial multiplication for all inputs."""
from pathlib import Path
import numpy as np
import torch,json
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
def replay(m,v,w,b,table,constant,seed=99991225,all_errors=False):
    rng=np.random.default_rng(seed)
    n=len(m) if constant else 128
    M,V,W,B=[torch.as_tensor(x,dtype=torch.float32) for x in (m,v,w,b)]
    y=V.expand(n,-1)
    state=np.zeros(n,dtype=int)
    cap=16384 if constant else 65536
    first=np.full(n,cap+1)
    earliest=None
    for t in range(0,cap,512):
        seq=np.broadcast_to(np.arange(n)[:,None],(n,512)) if constant else rng.integers(0,len(m),size=(n,512),dtype=np.int64)
        truth=np.empty_like(seq)
        states=[]
        for j,index in enumerate(seq.T):
            state=table[index,state]
            truth[:,j]=state
            y=torch.bmm(M if constant else M[index],y.unsqueeze(-1)).squeeze(-1)
            states.append(y)
        scores=torch.stack(states,dim=1)@W.T+B
        assert torch.isfinite(scores).all()
        wrong=scores.argmax(-1).numpy()!=truth
        if not constant and not all_errors:
            individual=np.flatnonzero(wrong.any(axis=0))
            if earliest is None and individual.size:earliest=int(t+1+individual[0])
            hit=np.flatnonzero(wrong.mean(axis=0)>.05)
            if hit.size:return int(t+1+hit[0]),earliest
        else:
            for i in np.flatnonzero((first>cap)&wrong.any(axis=1)):
                first[i]=t+wrong[i].argmax()+1
            if (first<=cap).all():break
    return first.tolist() if constant or all_errors else (65537,earliest or 65537)

if __name__=="__main__":
  data=np.load(root/"expanded.npz",allow_pickle=False)
  for name in sorted(k[:-2] for k in data if k.endswith("_m")):
    v,w,b,table=[data[name+"_"+k] for k in ("v","w","bias","table")]
    row={"id":name}
    for key in ("m","j","g","c","s"):
        mat=data[name+"_"+key]
        t95,earliest=replay(mat,v,w,b,table,False)
        row[key]=[t95,replay(mat,v,w,b,table,True),earliest]
    print(json.dumps(row),flush=True)
