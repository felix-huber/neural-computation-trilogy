import math,time,sys,json,random
from pathlib import Path
import torch as t
from torch import nn
import torch.nn.functional as F

assert __debug__
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.use_deterministic_algorithms(True)
D,L=48,21
modes=['add','decay','updates','shift','shift_updates']
seeds=[101,202,303,404,505]
grid=[(m,b,s,j) for m in modes for b in (0,1) for s in (0,1) for j in seeds]
random.Random(729).shuffle(grid)
def stories():
    a,b=[[r.strip() for r in Path(name+'.part').read_bytes().split(b'<|endoftext|>')[:-1]][:n] for name,n in [('train',500),('valid',50)]]
    assert len(a)==500 and len(b)==50 and min(map(len,a+b)) and not set(a)&set(b)
    def pack(rows):
        v=t.tensor(list(b'\n'.join(rows)))
        return v[:len(v)//(L+1)*(L+1)].reshape(-1,L+1)
    return pack(a),pack(b)

def task(base,edit,p,q,cmd):
    n=len(p)
    x=t.cat([base.gather(1,p),edit.gather(1,q),t.full_like(p,10)],1)
    key=t.cat([p,q,t.arange(7).expand(n,7)],1)
    bank=t.cat([t.zeros_like(p),t.ones_like(q),2+cmd.expand(n,7)],1)
    return t.stack((x,key,bank),2)

def validmask(n,bank,guided):
    z=t.ones(L,L,dtype=t.bool).tril().repeat(n+len(bank),1,1)
    z[n:,14:,:]=False
    z[n:,14:,:14]=True
    if guided:
        z[n:,14:,:7]=(bank[:,14,2]==2)[:,None,None]
        z[n:,14:,7:14]=(bank[:,14,2]==3)[:,None,None]
    return z.unsqueeze(1)

def norm(x):return F.rms_norm(x,(D,),eps=1e-6)
class Model(nn.Module):
    def __init__(self,m,b):
        super().__init__()
        self.mode,self.guided=m,b
        self.word=nn.Embedding(256,D)
        self.pos=nn.Parameter(t.randn(L,D)*.12)
        self.val=nn.Embedding(11,D)
        self.key=nn.Embedding(7,D)
        self.role=nn.Embedding(4,D)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.proj=nn.Linear(D,D,bias=False)
        self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.read=nn.Linear(D,256)
        self.digit=nn.Linear(D,10)
        self.query=nn.Parameter(t.zeros(4,D))
    def embed(self,text,tx):
        a=self.word(text)+self.pos
        v,k,b=tx.unbind(-1)
        bank=self.val(v)+self.key(k)+self.role(b)
        if self.guided==1:
            bank=bank.masked_fill(((b<2)&(b!=b[:,14:15]-2)).unsqueeze(-1),0.)
        return t.cat([a,bank]),validmask(len(text),tx,self.guided)
    def core(self,x,mask):
        q,k,v=self.qkv(norm(x)).view(len(x),L,3,3,D//3).permute(2,0,3,1,4).unbind()
        y=self.proj(F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape_as(x))
        return y+self.ff(norm(x+y))
    def loop(self,x,mask,counts,allsteps=False):
        h=x
        track=[]
        tail=[]
        outputs=[]
        for i,n in enumerate(counts):
            u=h
            if 'shift' in self.mode:
                u=norm(x[:n])+F.pad(norm(h[:,:-1]),(0,0,1,0))
            v=self.core(u,mask[:n])
            if 'updates' in self.mode:
                track=[w[:n] for w in track]+[v]
                r=t.stack(track,2)
                prior=t.arange(i+1,0,-1,dtype=x.dtype)*math.log(.25)
                z=norm(r)@self.query[min(i,3)]/math.sqrt(D)
                h=x[:n]+(r*(z+prior).softmax(-1).unsqueeze(-1)).sum(2)*prior.exp().sum()
            elif self.mode=='decay':
                h=x[:n]+.25*(h-x[:n]+v)
            else:
                h=h+v
            if allsteps:outputs.append(h)
            cut=counts[i+1] if i+1<len(counts) else 0
            tail.append(h[cut:])
            h=h[:cut]
        return outputs if allsteps else t.cat(tail[::-1])
    def scores(self,h,n):
        return self.read(norm(h[:n])),self.digit(norm(h[n:,14:]))
def train(index,steps=300):
    m,b,s,j=grid[index]
    t.manual_seed(j)
    model=Model(m,b)
    opt=t.optim.AdamW(model.parameters(),lr=.004)
    gen=t.Generator().manual_seed(j+600)
    texts,_=stories()
    start=time.perf_counter()
    for i in range(steps):
        text=texts[t.randint(len(texts),(16,),generator=gen)]
        a=t.randint(10,(16,7),generator=gen)
        e=t.randint(10,(16,7),generator=gen)
        cmd=t.randint(2,(16,1),generator=gen)
        p,q=t.rand(2,16,7,generator=gen).argsort(-1)
        tx=task(a,e,p,q,cmd)
        x,mask=model.embed(text[:,:-1],tx)
        order=t.randperm(32,generator=gen)
        h=model.loop(x[order],mask[order],[32,18,10,4] if s else [32,32])[order.argsort()]
        logits,dig=model.scores(h,16)
        l1=F.cross_entropy(logits.flatten(0,1),text[:,1:].flatten())
        l2=F.cross_entropy(dig.flatten(0,1),t.where(cmd.bool(),e,a).flatten())
        loss=l1+l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    assert math.isfinite(loss.item()) and all(z.device.type=='cpu' for z in model.parameters())
    return model,dict(id=index,mode=m,host=b,mixed=s,seed=j,steps=steps,train_s=time.perf_counter()-start,lm=l1.item(),aux=l2.item(),params=sum(p.numel() for p in model.parameters()))
def run(index):
    net,r=train(index)
    t.save(net.state_dict(),f'weights/{index}.pt')
    print(json.dumps(r),flush=True)
    return r
if __name__=='__main__':
    if len(sys.argv)>1:
        print(train(0,20)[1])
    else:
        import multiprocessing as mp,subprocess
        Path('weights').mkdir(exist_ok=True)
        with mp.get_context('spawn').Pool(6) as pool:
            result=[]
            for row in pool.imap_unordered(run,range(100)):
                result.append(row)
                if len(result)%10==0:
                    print(subprocess.check_output(['sysctl','vm.swapusage'],text=True).strip(),flush=True)
                    print([l for l in subprocess.check_output(['vm_stat'],text=True).splitlines() if 'Swapout' in l],flush=True)
        Path('train.json').write_text(json.dumps(sorted(result,key=lambda r:r['id']),indent=1))
