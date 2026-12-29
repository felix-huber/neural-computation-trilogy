"""Change when rounding happens. Same chosen FP16 channels, same checkpoint family."""
from experiment import *
from train import norm
from itertools import product

def radii(a,g):
    eps=32*2**-23
    M=np.abs(a).max(0)
    B=(M*(1+eps)+1e-10)/(1-g-eps)
    eta=eps*(B+M)+1e-10
    return B,eta,eta+(M+eta)*2**-11+2**-25+1e-12

def innovation(t):
    a,g=t
    rho=radii(a,g)[2]
    return np.abs(a[pairs[0]]-a[pairs[1]])>2*rho

def measure(T):
    singles=np.flatnonzero(T.all(0)).tolist()
    masks=[int.from_bytes(b.tobytes(),"little") for b in np.packbits(~T.T,axis=1)]
    count=0
    best=T.shape[0]+1
    chosen=None
    for i,j in combinations(range(T.shape[1]),2):
        intersect=(masks[i]&masks[j]).bit_count()
        count+=int(intersect==0)
        if intersect<best: best,chosen=intersect,[i,j]
    return dict(single_count=len(singles),first_single=singles[:1],pair_count=count,
                fewest_misses=best,first_best_pair=chosen)

def stored(t,js):
    a,g=t
    B,eta,rho=radii(a,g)
    return (eta+(1+g)*(B*2**-11+2**-25)+1e-12)[js]

@torch.inference_mode()
def live(seed,t,js,calibrated,callback=None):
    # One recurrent update per row, model.bind with the preceding state.
    # Start with all ordered transitions, long identical runs and random writes.
    m=Model('C')
    m.load_state_dict(torch.load(f"C{seed}.pt",map_location="cpu",weights_only=True))
    m.eval()
    ids=np.array([v for p in product(range(70),repeat=2) for v in p]+
        [x for x in range(70) for _ in range(128)]+
        np.random.default_rng(seed+29).integers(0,70,size=8192).tolist())
    # Parallel streams keep consecutive equal writes together.
    ids=ids.reshape(4,-1)
    h=torch.from_numpy(ids)
    old=None
    snaps=[np.zeros((len(ids),len(js)))]
    for i in range(ids.shape[1]):
        d=h[:,i:i+1]
        old=m.bind((d%10).expand(-1,7),d//10,old)
        snaps.append(old[0].flatten(1)[:,js].double().numpy())
    states=np.stack(snaps,axis=1)
    if callback is not None:return callback(ids,states)
    return score(t,js,calibrated,ids,states)

def score(t,js,calibrated,ids,snaps):
    a,g=t
    B,eta,rho=radii(a,g)
    z=snaps[:,1:]-g*snaps[:,:-1]
    truth=a[ids][:,:,js]
    assert np.all(np.abs(z-truth)<=eta[js]) and np.all(abs(snaps)<=B[js])
    def half(x):return x.astype(np.float16).astype(np.float64)
    def decode(y,rad):
        match=(np.abs(y[:,:,None,:]-a[:,js])<=rad).all(-1)
        assert np.take_along_axis(match,ids[:,:,None],axis=-1).all()
        counts=match.sum(-1)
        return dict(ambiguous=int((counts>1).sum()),wrong_if_first=int((match.argmax(-1)!=ids).sum()))
    before=decode(half(z),rho[js])
    after=decode(half(snaps[:,1:])-g*half(snaps[:,:-1]),stored(t,js))
    if calibrated:assert not after["ambiguous"]
    else:assert not before["ambiguous"]
    return dict(events=ids.size,innovation=before,snapshot=after)

if __name__=="__main__":
    data=[extract(s) for s in seeds]
    T=np.vstack([innovation(t) for t in data])
    out=measure(T)
    print(out,flush=True)
    js=out["first_single"] or out["first_best_pair"]
    assert T[:,js].any(1).all()
    out["shared"]=js
    receipt=json.loads(Path("experiment.json").read_text())["surveys"]["11"]
    routing=[next(receipt["examples"][str(mask)] for mask in receipt["optimal_menu_masks"]
                  if mask>>i&1) for i in range(5)]
    out["routed"]=routing
    out["worlds"]={s:{"shared":live(s,t,js,False),"routed":live(s,t,r,True)}
                   for s,t,r in zip(seeds,data,routing)}
    print(out["worlds"])
    Path("frame.json").write_text(json.dumps(out,indent=2)+"\n")

