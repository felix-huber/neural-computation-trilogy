"""Remove checkpoint identity at the receiver. Hunt for true aliases after rounding."""
from frame import *
def decode_all(data,js):
    centers=np.vstack([a[:,js] for a,g in data])
    widths=np.vstack([np.broadcast_to(radii(a,g)[2][js],(70,len(js))) for a,g in data])
    return centers,widths

def first(data):
    a,r=decode_all(data,list(range(1024)))
    i,j=np.triu_indices(350,1)
    # Exact first feasible pair in lexicographic order, or exhaust.
    for u in range(1023):
        mask=(abs(a[i,u]-a[j,u])<=r[i,u]+r[j,u])
        l,h=i[mask],j[mask]
        good=(abs(a[l,u+1:]-a[h,u+1:])>r[l,u+1:]+r[h,u+1:]).all(0)
        if good.any():return [u,int(np.flatnonzero(good)[0]+u+1)]
    raise ValueError("no pair")

def replay(index,data,js):
    a,g=data[index]
    centers,widths=decode_all(data,js)
    assert np.all(abs(centers)<65000)
    def test(ids,s):
        raw=s[:,1:]-g*s[:,:-1]
        z=raw.astype(np.float16).astype(np.float64)
        hit=(abs(z[:,:,None,:]-centers)<=widths).all(-1)
        assert np.all(hit.sum(-1)==1)
        assert np.array_equal(hit.argmax(-1),ids+70*index)
        return int(ids.size)
    return live(seeds[index],(a,g),js,False,test)

@torch.inference_mode()
def collision(seed,js,first_joint,calibrated):
    m=Model('C')
    m.load_state_dict(torch.load(f"C{seed}.pt",map_location="cpu",weights_only=True))
    m.eval()
    ids=torch.arange(70)[:,None]
    def change(d,old):
        return m.bind((d%10).expand(-1,7),d//10,old)
    state=None
    for _ in range(160):
        state=change(ids,state)
    # One prefix per anchor, then all possible final writes, identical past within a row.
    for k in range(70):
        prior=tuple(x[k:k+1].expand(70,*x.shape[1:]) for x in state)
        final=change(ids,prior)[0].flatten(1)[:,js]
        seen={}
        for i,row in enumerate(final.half().tolist()):
            p=tuple(row)
            if p in seen:
                j=seen[p]
                prior_xy=prior[0].flatten(1)[:,js].double()
                g=float(m.blocks[0].gamma.sigmoid())
                residual=(final[[j,i]].double()-g*prior_xy[[j,i]]).half().double()
                assert not torch.equal(residual[0],residual[1])
                a,_=extract(seed)
                hit=(abs(residual.numpy()[:,None,:]-a[:,js])<=radii(a,g)[2][js]).all(-1)
                assert np.all(hit.sum(1)==1) and hit.argmax(1).tolist()==[j,i]
                if js==first_joint:
                    centers,widths=decode_all(calibrated,js)
                    match=(abs(residual.numpy()[:,None,:]-centers)<=widths).all(-1)
                    assert np.all(match.sum(1)==1)
                    assert match.argmax(1).tolist()==[70*seeds.index(seed)+x for x in [j,i]]
                return dict(seed=seed,prefix_atom=k,repetitions=160,alternatives=[j,i],
                            residual=residual.tolist(),
                            final_float=final[[j,i]].tolist(),observed=row)
            seen[p]=i
    return None

if __name__=="__main__":
    data=[extract(s) for s in seeds]
    js=first(data)
    print("first joint",js,flush=True)
    results=[replay(i,data,js) for i in range(len(data))]
    out=dict(joint_pair=js,unique_correct=results,aliases={})
    for taps in sorted(set([(0,1),tuple(js)])):
        out["aliases"][str(taps)]=[collision(s,list(taps),js,data) for s in seeds]
    print(out)
    Path("blind.json").write_text(json.dumps(out,indent=2)+"\n")

