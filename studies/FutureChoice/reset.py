"""Fixed single-event float32 CPU kernel, two rows per call. Check reset by extrema."""
from edits import *
from blind import extract,decode_all
import numpy as np
@torch.inference_mode()
def run(seed,idx,centers,widths):
    m=load(seed)
    g=float(m.blocks[0].gamma.sigmoid())
    def advance(st,x):
        key=m.emb(x//10+256)+m.emb(x%10+263)
        return m.blocks[0].save(torch.nn.functional.normalize(key,dim=-1,eps=1e-8),st)
    base=bind(m,torch.tensor([[7,13,28,47,51,60,2,39]]).expand(2,-1))
    def extrema():
        x=torch.ones_like(base[0])*16
        x[0]*=-1
        return (x,*base[1:])
    assert base[0].abs().max()<=16 and 0<g<1
    def bits(x):return x.contiguous().view(torch.int32)
    def matches(a,b):
        return all(torch.equal(bits(x),bits(y)) for x,y in zip(a,b))
    def row(s,i):return tuple(t[i] for t in s)
    checkpoint=[]
    predictions=[]
    anchors=[]
    for token in range(70):
        x=torch.full((2,1),token)
        s=advance(extrema(),x)
        assert s[0].abs().max()<=16 and (s[0][0]<=s[0][1]).all()
        secret=advance(base,x)
        assert matches(row(secret,0),row(secret,1))
        z=(secret[0].double()-g*base[0].double()).flatten(1)[0,[0,6]].numpy().astype(np.float16).astype(np.float64)
        hit=(abs(z-centers)<=widths).all(1)
        assert hit.sum()==1 and hit.argmax()==70*idx+token
        code=int(hit.argmax()%70)
        checkpoint.append(code)
        anchors.append(row(secret,0))
        predictions.append(tuple(output(m,secret)[0].argmax(-1).tolist()))
    assert not any(matches(a,b) for a,b in combinations(anchors,2))
    suffix=torch.randint(70,(512,),generator=torch.Generator().manual_seed(7401))
    state=extrema()
    first=None
    for i,t in enumerate(suffix,1):
        state=advance(state,t.expand(2,1))
        assert torch.isfinite(state[0]).all() and (state[0][0]<=state[0][1]).all()
        if first is None and (state[0][0]==state[0][1]).all() and (state[0]!=0).all() and i>=8:
            first=i
    assert first and matches(row(state,0),row(state,1))
    assert (state[0]!=0).all()
    # Restoring each possible past using only a packed 7-bit ID and common context.
    for j,c in enumerate(checkpoint):
        recovered=advance(base,torch.full((2,1),int.from_bytes(bytes([c]),"little") & 127))
        assert matches(row(recovered,0),anchors[j])
    # Each hidden write now starts from the same public reset state.
    common=state
    after=[]
    joint=[]
    for token in range(70):
        s=advance(common,torch.full((2,1),token))
        after.append(row(s,0))
        z=(s[0].double()-g*common[0].double()).flatten(1)[0,[0,6]].numpy().astype(np.float16).astype(np.float64)
        hit=(abs(z-centers)<=widths).all(1)
        assert hit.sum()==1 and hit.argmax()==idx*70+token
        joint.append(int(hit.argmax()%70))
    assert not any(matches(a,b) for a,b in combinations(after,2))
    # Actual packed bitstream. A decoder gets the high q bits only on demand.
    sequence=torch.randint(64,(32,),generator=torch.Generator().manual_seed(seed+7)).tolist()
    widths_by_q=[]
    for q in range(7):
        l=6-q
        archive=sum((joint[v]%(1<<l))<<(l*j) for j,v in enumerate(sequence))
        wire=archive.to_bytes(4*l,"little")
        for j,v in enumerate(sequence):
            tag=(int.from_bytes(wire,"little")>>(l*j))% (1<<l)
            reply=v>>l
            number=(reply<<l)+tag
            reconstructed=advance(common,torch.full((2,1),number))
            assert matches(row(reconstructed,0),after[v])
        widths_by_q.append(len(wire)*8)
    # Execute a smaller continuous chain with actual resets and recover each target.
    carry=common
    real=[]
    for v in sequence[:4]:
        carry=advance(carry,torch.full((2,1),v))
        real.append(row(carry,0))
        for _ in range(2):
            for t in suffix:
                carry=advance(carry,t.expand(2,1))
        assert matches(carry,common)
    assert all(matches(a,after[v]) for a,v in zip(real,sequence))
    return dict(seed=seed,g=g,first_extrema_equal=first,bound=16,block=len(suffix),
                post_reset_classes=len(after),bits_by_q=widths_by_q,chain_recovered=len(real),
                state_classes=len(anchors),digit_classes=len(set(predictions)),restored=len(checkpoint),
                differing_outputs=[predictions[18],predictions[25]])
if __name__=="__main__":
    data=[extract(s) for s in seeds]
    A,W=decode_all(data,[0,6])
    runs=[]
    for i,s in enumerate(seeds):
        r=run(s,i,A,W)
        runs.append(r)
        print(r)
    Path("reset.json").write_text(json.dumps(runs,indent=2)+"\n")

