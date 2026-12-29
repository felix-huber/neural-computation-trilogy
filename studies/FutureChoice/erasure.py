"""Exact float32 ambiguity of the complete endpoint and every one-event omission."""
from edits import *
from blind import extract,decode_all
import numpy as np
@torch.inference_mode()
def run(seed,idx,data,centers,widths):
    m=load(seed)
    g=data[idx][1]
    # Eight permanent context writes and a different ninth write in the two worlds.
    prefix=torch.tensor([[7,13,28,47,51,60,2,39,x] for x in (18,25)])
    suffix=torch.randint(70,(384,),generator=torch.Generator().manual_seed(7401))
    ids=torch.cat((prefix,suffix[None,:].expand(2,-1)),1)
    def advance(st,x):
        key=m.emb(x//10+256)+m.emb(x%10+263)
        return m.blocks[0].save(torch.nn.functional.normalize(key,dim=-1,eps=1e-8),st)
    base=bind(m,prefix[:,:8])
    secret=advance(base,prefix[:,8:])
    ref=output(m,secret)
    assert not torch.equal(ref[0],ref[1])
    def taps(S):return S[0].flatten(1)[:,[0,6]].double().numpy()
    def event(old,new):
        z=(taps(new)-g*taps(old)).astype(np.float16).astype(np.float64)
        hit=(abs(z[:,None,:]-centers)<=widths).all(2)
        assert np.all(hit.sum(1)==1)
        return hit.argmax(1)
    wire=[event(base,secret)]
    # Accumulate all single deletions, using the live block on each prefix.
    # Row 0 is unedited. At each step add the old row 0 as the latest omission.
    acc=tuple(torch.cat([a,b]) for a,b in zip(secret,base))
    def same(a,b):
        return torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))
    trace=[]
    for n,t in enumerate(suffix,1):
        keep=tuple(a[:2] for a in acc)
        nxt=advance(acc,t.expand(len(acc[0]),1))
        wire.append(event(keep,tuple(a[:2] for a in nxt)))
        acc=tuple(torch.cat([a,b]) for a,b in zip(nxt,keep))
        if n%16==0:
            flat=[a.contiguous().view(torch.int32) for a in acc]
            unequal=sum(int((a[::2]!=a[1::2]).sum()) for a in flat)
            trace.append([n,unequal])
            if not unequal:break
    assert all(same(a[::2],a[1::2]) for a in acc)
    ids=ids[:,:n+9]
    assert len(acc[0])==2*(n+2)
    # Check every archive row against a second batched sequential replay with
    # one write omitted in each trace, holding the eight context writes fixed.
    pos=torch.arange(n+1).expand(n+1,n+1)
    rem=pos[~torch.eye(n+1,dtype=torch.bool)].reshape(n+1,n)
    histories=ids[:,8:][:,rem].transpose(0,1).reshape(-1,n)
    check=tuple(torch.cat([x]*(n+1)) for x in base)
    for t in histories.T:
        check=advance(check,t[:,None])
    assert all(same(x[2:],y) for x,y in zip(acc,check))
    decoded=np.stack(wire,axis=1)
    assert np.array_equal(decoded,ids[:,8:].numpy()+idx*70)
    restored=advance(base,torch.tensor(decoded[:,:1]%70))
    assert all(same(a,b) for a,b in zip(restored,secret))
    return dict(seed=seed,n=n,archive_records_per_world=n+2,
                matched_bits_per_world=sum(x[::2].numel()*32 for x in acc),
                unequal_words_by_length=trace,restored_identical=True,
                decoded_writes=int(decoded.size),original_digits=ref.argmax(-1).tolist(),
                differing_queries=int((ref.argmax(-1)[0]!=ref.argmax(-1)[1]).sum()),
                logit_gap=float((ref[0]-ref[1]).abs().max()))
if __name__=="__main__":
    data=[extract(s) for s in seeds]
    A,W=decode_all(data,[0,6])
    runs=[]
    for i,s in enumerate(seeds):
        r=run(s,i,data,A,W)
        runs.append(r)
        print(r)
    Path("erasure.json").write_text(json.dumps(runs,indent=2)+"\n")

