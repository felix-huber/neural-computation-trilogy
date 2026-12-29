"""Run in the same folder as the five D checkpoints plus train.py and weights.py."""
from train import seeds,torch,Model
from weights import step
from pathlib import Path
import json
assert __debug__

def panel(seed,gap,n=512):
    r=torch.Generator().manual_seed(7430281+seed+891226+gap+2*345)
    order=torch.rand(n,7,generator=r).argsort(1)
    first,rest=order[:,:2],order[:,2:]
    key=rest.gather(1,torch.randint(5,(n,gap),generator=r))
    v=torch.randint(10,(n,2),generator=r)
    v2=(v+1+torch.randint(9,(n,2),generator=r))%10
    labels=torch.cat([v,v2],0)
    q=first.repeat(2,1)
    x=torch.cat([q*10+labels,(key*10+torch.randint(10,(n,gap),generator=r)).repeat(2,1)],1)
    return x,q,labels

def packed(x):
    # No query or protected address is known to the encoder. Zero is unset.
    place=11**torch.arange(7)
    z=torch.zeros(len(x),dtype=torch.long)
    for symbol in x.T:
        base=place[symbol//10]
        z+=(symbol%10+1-z//base%11)*base
    assert (z<11**7).all()
    return b''.join(i.to_bytes(4,'little') for i in z.tolist())

def unpack(buf):
    ids=torch.tensor([int.from_bytes(buf[i:i+4],'little') for i in range(0,len(buf),4)])
    return ids[:,None]//(11**torch.arange(7))%11-1

def score(pred,y):
    return int((pred==y).all(1).reshape(2,-1).all(0).sum())

@torch.inference_mode()
def run():
    old=json.loads(Path('clock.json').read_text())
    rows=[]
    for seed in seeds:
        m=Model('C')
        m.load_state_dict(torch.load(f'D_{seed}.pt',map_location='cpu',weights_only=True))
        m.eval()
        A,K,V=(torch.stack([x[0] for x in group]) for group in zip(*(step(m,None,i) for i in range(70))))
        K,V=K.squeeze(2),V.squeeze(2)
        g=float(m.blocks[0].gamma.sigmoid())
        # The reader needs two slots for top-2. Bind the canonical event twice.
        a=torch.arange(70)
        repeated=(A+g*A,K.unsqueeze(2).repeat(1,1,2,1),V.unsqueeze(2).repeat(1,1,2,1))
        pred=m.probe(repeated,(a//10)[:,None]).argmax(-1).flatten()
        for gap in (32,64):
            x,q,y=panel(seed,gap)
            vals=unpack(packed(x))
            # Independently validate every key, even the absent ones.
            for line,z in zip(x.tolist(),vals.tolist()):
                latest=[-1]*7
                for token in line:latest[token//10]=token%10
                assert z==latest
            read=vals.gather(1,q)
            assert (read>=0).all()
            r=dict(seed=seed,gap=gap,table_correct=int((pred==a%10).sum()),direct=score(read,y),
                   repeated=score(pred[10*q+read],y))
            prev=next(row for row in old if row['arm']=='D' and row['seed']==seed and row['gap']==gap)
            for name,rate in [('native',g),('early',float(torch.tensor(.97)))]:
                S=torch.zeros(len(x),4,16,16)
                for tok in x.T:S=A[tok]+rate*S
                last=x[:,-8:]
                state=(S,K[last].transpose(1,2),V[last].transpose(1,2))
                r[name]=score(m.probe(state,q).argmax(-1),y)
                assert r[name]==prev[name]
            rows.append(r)
    p=Path('bridge.json')
    if p.exists():assert rows==json.loads(p.read_text())
    else:p.write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
    for gap in (32,64):
        print(gap,{k:sum(r[k] for r in rows if r['gap']==gap) for k in ('direct','repeated','native','early')})

if __name__=='__main__':run()

