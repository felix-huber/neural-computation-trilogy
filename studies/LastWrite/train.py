import math,time,sys,json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
D,H,R=64,4,16
seeds=[101,202,303,404,505]
steps=300
def norm(x):return F.normalize(x,dim=-1,eps=1e-8)
def opt(p):return math.log(p/(1-p))
class Block(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.q,self.k,self.v,self.out=[nn.Linear(D,D,bias=False) for _ in range(4)]
        self.alpha=nn.Parameter(torch.full((D,),opt(.05)))
        self.gamma=nn.Parameter(torch.tensor(opt(.95)))
        self.pk=nn.Parameter(torch.randn(8,R)*.02)
        self.pv=nn.Parameter(torch.randn(8,R)*.02)
    def split(self,x):
        return x.reshape(len(x),-1,H,R).transpose(1,2)
    def project(self,x):
        return norm(self.split(self.q(x))),norm(self.split(self.k(x))),self.split(self.v(x))
    def read(self,x,q,k,rec,keys,vals,mask=None):
        page=(k@self.pk.T).softmax(-1)@self.pv
        h=rec
        if self.mode!='A':
            s=(q@keys.transpose(-1,-2))*12
            if mask is not None:s=s.masked_fill(~mask,-torch.inf)
            w,ids=s.topk(2,-1)
            w=w.softmax(-1)
            if mask is None:
                rows=vals.gather(2,ids.flatten(2).unsqueeze(-1).expand(-1,-1,-1,R)).reshape(*ids.shape,R)
                slot=(rows*w.unsqueeze(-1)).sum(-2)
            else:
                slot=torch.zeros_like(s).scatter(-1,ids,w)@vals
            h=rec+slot if self.mode=="B" else .5*(norm(slot)+norm(rec))
        y=norm(self.out((h+page).transpose(1,2).reshape_as(x)))
        return norm(x+self.alpha.sigmoid()*(y-x)),y
    def forward(self,x):
        q,k,v=self.project(x)
        t=torch.arange(x.size(1))
        l=t[:,None]-t[None,:]
        L=(l>0)*self.gamma.sigmoid()**(l-1).clamp_min(0)
        rec=((q@k.transpose(-1,-2))*L)@v
        return self.read(x,q,k,rec,k,v,(l>0)&(l<=8) | ((l==0)&(t[:,None]==0)))[0]
    def save(self,x,old=None):
        _,k,v=self.project(x)
        g=self.gamma.sigmoid()
        w=g**torch.arange(x.size(1)-1,-1,-1)
        S=k.transpose(-2,-1)@(v*w[:,None])
        if old is not None:
            S=S+g**x.size(1)*old[0]
            k=torch.cat([old[1],k],2)
            v=torch.cat([old[2],v],2)
        return S,k[:,:,-8:].clone(),v[:,:,-8:].clone()
    def probe(self,x,state):
        q,k,_=self.project(x)
        return self.read(x,q,k,q@state[0],state[1],state[2])[1]

class Model(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.emb=nn.Embedding(273,D)
        self.blocks=nn.ModuleList(Block(mode) for _ in range(2))
        self.head=nn.Linear(D,256,bias=False)
        self.digit=nn.Linear(D,10,bias=False)
        self.scale=nn.Parameter(torch.tensor(5.))
        with torch.no_grad():
            for m in (self.emb,self.head,self.digit):m.weight.copy_(norm(m.weight))
    def lm(self,batch):
        x=self.emb(batch[:,:-1])
        for b in self.blocks:x=b(x)
        return F.cross_entropy((self.head(x)*self.scale).flatten(0,1),batch[:,1:].flatten())
    def bind(self,values,permutation,old=None):
        x=norm(self.emb(permutation+256)+self.emb(values.gather(1,permutation)+263))
        return self.blocks[0].save(x,old)
    def probe(self,state,slots):
        y=self.blocks[0].probe(self.emb(slots+256),state)
        return self.digit(y)*self.scale
    def aux(self,values,permutation):
        state=self.bind(values,permutation)
        slots=torch.arange(7).expand(len(values),-1)
        return F.cross_entropy(self.probe(state,slots).flatten(0,1),values.flatten())
def stories():
    a,b=[[r.strip() for r in Path(name+'.part').read_bytes().split(b'<|endoftext|>')[:-1]][:n] for name,n in [('train',500),('valid',50)]]
    assert len(a)==500 and len(b)==50 and min(map(len,a+b)) and not set(a)&set(b)
    def pack(rows):
        raw=torch.tensor(list(b'\n'.join(rows)),dtype=torch.long)
        return raw[:len(raw)//65*65].reshape(-1,65)
    return pack(a),pack(b)
def train(seed,mode,limit):
    trainset,val=stories()
    torch.manual_seed(seed)
    m=Model(mode)
    assert all(p.device.type=='cpu' for p in m.parameters())
    rng=torch.Generator().manual_seed(seed+600)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.003)
    t=time.perf_counter()
    for i in range(limit):
        b=trainset[torch.randint(len(trainset),(16,),generator=rng)]
        labels=torch.randint(10,(64,7),generator=rng)
        perm=torch.rand(64,7,generator=rng).argsort(1)
        lm=m.lm(b)
        aux=m.aux(labels,perm)
        loss=lm+aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    elapsed=time.perf_counter()-t
    m.eval()
    with torch.no_grad():
        val_loss=sum(len(b)*m.lm(b).item() for b in val.split(16))/len(val)
        assert math.isfinite(val_loss)
    result=dict(seed=seed,mode=mode,params=sum(p.numel() for p in m.parameters()),steps=limit,seconds=elapsed,aux_last=aux.item(),lm_last=lm.item(),val_bytes=len(val)*64,val_loss=val_loss,train_windows=len(trainset),gamma=m.blocks[0].gamma.sigmoid().item())
    print(json.dumps(result),flush=True)
    if limit==steps:
        torch.save(m.state_dict(),f'{mode}{seed}.pt')
        Path(f'{mode}{seed}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for i,s in enumerate(seeds if len(sys.argv)==1 else [101]):
        for mode in ('ABC'[i%3:]+'ABC'[:i%3]):
            train(s,mode,steps if len(sys.argv)==1 else 4)
