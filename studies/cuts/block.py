import math, json, time, hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
def norm(x):
    return x/(x.norm(dim=-1,keepdim=True)+1e-8)

class Block(nn.Module):
    def __init__(self,D=160,H=4):
        super().__init__()
        self.H=H
        self.d=D//H
        self.q,self.k,self.v,self.o=[nn.Linear(D,D,bias=False) for _ in range(4)]
        self.alpha=nn.Parameter(torch.full((D,),.05))
        self.gamma=nn.Parameter(torch.tensor(.95))
        self.keys=nn.Parameter(torch.randn(8,self.d)*.02)
        self.values=nn.Parameter(torch.randn(8,self.d)*.02)
    def forward(self,x,page=8,scan=False,context=True):
        B,T,D=x.shape
        def heads(l):
            return l(x).view(B,T,self.H,self.d).transpose(1,2)
        q,k,v=norm(heads(self.q)),norm(heads(self.k)),heads(self.v)
        g=self.gamma.sigmoid()
        if not context:
            c=0
        elif scan:
            state=x.new_zeros(B,self.H,self.d,self.d)
            outputs=[]
            for j in range(T):
                outputs.append(torch.einsum('bhk,bhkv->bhv',q[:,:,j],state))
                state=g*state+torch.einsum('bhk,bhv->bhkv',k[:,:,j],v[:,:,j])
            c=torch.stack(outputs,dim=2)
        else:
            t=torch.arange(T)
            lag=t[:,None]-t[None,:]-1
            decay=(lag>=0)*g.pow(lag.clamp_min(0))
            c=((q@k.transpose(-1,-2))*decay)@v
        if page>0:
            s=k@self.keys.T
            if page<8:
                z,ix=s.topk(page)
                s=torch.full_like(s,-torch.inf).scatter(-1,ix,z)
            m=s.softmax(-1)@self.values
        elif page==-3:
            m=self.origin+k@self.linear
        elif page==-2:
            mean=self.values.mean(0)
            correction=self.keys.T@(self.values-mean)/8
            m=mean+k@correction
        elif page==-1:
            m=self.values.mean(0).expand_as(k)
        else:
            m=torch.zeros_like(k)
        h=norm(self.o((c+m).transpose(1,2).reshape(B,T,D)))
        return norm(x+self.alpha.sigmoid()*(h-x))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(256,160)
        self.blocks=nn.ModuleList(Block() for _ in range(6))
        self.out=nn.Linear(160,256,bias=False)
        self.scale=nn.Parameter(torch.tensor([5.]))
        with torch.no_grad():
            for m in [self.embed,self.out]:m.weight.copy_(norm(m.weight))
    def forward(self,x,**kw):
        h=self.embed(x)
        for b in self.blocks:h=b(h,**kw)
        return self.out(h)*self.scale

def corpus():
    raw=Path('corpus.part').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='1c00f67921651ecf58c88044983fa9fe93ce4b3a372d2633bfc1d1de9dd3710a'
    stories=[s.strip() for s in raw.split(b'<|endoftext|>')[:-1]]
    assert len(stories)>=550 and not set(stories[:500])&set(stories[500:550])
    def windows(parts):
        b=torch.tensor(list(b'\n'.join(parts)),dtype=torch.long)
        return b[:(len(b)//65)*65].reshape(-1,65)
    a=windows(stories[:500])
    bad=windows([stories[i] for i in range(500,50)])
    assert len(bad)==0
    return a,windows(stories[500:550])

def loss(y,b):
    return F.cross_entropy(y.flatten(0,1),b[:,1:].reshape(-1))

def train(seed=42):
    tr,va=corpus()
    torch.manual_seed(seed)
    m=Model()
    assert all(p.device.type=='cpu' for p in m.parameters())
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    print(torch.__version__,len(tr),len(va),sum(p.numel() for p in m.parameters()))
    steps=[]
    start=time.perf_counter()
    for i in range(180):
        b=tr[torch.randint(len(tr),(16,))]
        l=loss(m(b[:,:-1]),b)
        opt.zero_grad()
        l.backward()
        opt.step()
        if i in (0,39,79,119,159,179):
            steps.append([i+1,l.item()])
            print(steps[-1],time.perf_counter()-start)
    info=dict(torch=torch.__version__,seed=seed,train_windows=len(tr),val_windows=len(va),steps=steps,train_s=time.perf_counter()-start,
        parameters=sum(p.numel() for p in m.parameters()),decay=[b.gamma.sigmoid().item() for b in m.blocks],mix=[b.alpha.sigmoid().mean().item() for b in m.blocks])
    torch.save(m.state_dict(),'block%d.pt'%seed)
    Path('training%d.json'%seed).write_text(json.dumps(info,indent=2))
    print(info)
    return m
if __name__=='__main__':train()
