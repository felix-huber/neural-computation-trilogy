"""Shared byte grammar, fixed slot semantics. Abort is a host-supplied prefix restore."""
import statistics
from block import *
assert __debug__
tr,val=corpus()
weight=1.5
def records(g,n,length):
    keys=torch.randint(4,(n,length),generator=g)
    keys[:,:4]=torch.arange(4)
    table=torch.randint(10,(n,4),generator=g)
    seq=[]
    for i,k in enumerate(keys.T):
        b=torch.arange(n)
        new=(torch.rand(n,generator=g)<.22) & (i>=4)
        table[b,k]=(table[b,k]+new*torch.randint(1,10,(n,),generator=g))%10
        seq.extend([k+65,table[b,k]+48])
    return torch.stack(seq,1),table
def histories():
    g=torch.Generator().manual_seed(9713)
    x,v=records(g,128,20)
    # Four stages. Commit one independent change following abort.
    def change(a,b,k):
        b=b.clone()
        b[:,k]=(b[:,k]+1)%10
        return torch.cat([a,torch.stack([torch.full_like(b[:,k],65+k),48+b[:,k]],1)],1),b
    stage=[(x,v),change(x,v,0),(x.clone(),v.clone()),change(x,v,1)]
    for h,t in stage:
        q=torch.arange(65,69).repeat(128).view(-1,1)
        yield torch.cat([h.repeat_interleave(4,0),q],1),t.flatten()+48
def slots(x,sel=None):
    n,t=x.shape
    if sel is None: sel=torch.arange(n*t)
    b,j=sel//t,sel%t
    i=torch.arange(t)
    valid=(i<j[:,None])&(x[b]==x[b,j,None])
    ix=(valid*(i+1)).topk(2).values
    return x[b[:,None],ix],(ix>0)*x.new_tensor([.75,.25],dtype=torch.float32)
def logits(m,x,arm):
    if arm=='B':
        ids,w=slots(x)
        obs=(m.embed(ids)*w[:,:,None]).sum(1).reshape(*x.shape,-1)
        h=m.embed(x)
        for block in m.blocks[:-1]:h=block(h)
        return m.out(m.blocks[-1](norm(h+obs)))*m.scale
    base=m(x)
    if arm=='A':return base
    ids,w=slots(x)
    return base.flatten(0,1).scatter_add(1,ids,w*weight).view_as(base)
def fit(seed,arm):
    torch.manual_seed(seed)
    m=Model()
    for b in m.blocks:
        with torch.no_grad():
            b.gamma.fill_(math.log(19))
            b.alpha.fill_(-math.log(19))
    g=torch.Generator().manual_seed(2026+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    start=time.perf_counter()
    for _ in range(180):
        x=tr[torch.randint(len(tr),(12,),generator=g)]
        y,_=records(g,4,33)
        batch=torch.cat([x,y[:,:65]])
        l=loss(logits(m,batch[:,:-1],arm),batch)
        opt.zero_grad()
        l.backward()
        opt.step()
    return m.eval(),time.perf_counter()-start
@torch.inference_mode()
def gated(m,x,final=False):
    base=m(x)
    z=base[:,-1] if final else base.flatten(0,1)
    candidates=z.topk(2).values
    sel=torch.where(candidates[:,0]-candidates[:,1]<=weight+1e-5)[0]
    ids,w=slots(x,sel*x.size(1)+x.size(1)-1 if final else sel)
    ans=z.argmax(-1)
    draft=ans[sel]
    new=z[sel].scatter_add(1,ids,w*weight).argmax(-1)
    ans[sel]=new
    return ans,len(sel),int((new!=draft).sum())
@torch.inference_mode()
def test(m,arm):
    h=[]
    for x,y in histories():
        z=logits(m,x,arm)[:,-1].argmax(1)
        h.append((z==y).view(128,4))
    h=torch.stack(h)
    out=dict(by_stage=h.sum((1,2)).tolist(),whole=int(h.all(0).all(1).sum()),incorrect=int((~h).sum()))
    timed=[]
    for _ in range(3):
        start=time.perf_counter()
        z=torch.cat([logits(m,s[:,:-1],arm) for s in val.split(16)])
        ref=z.argmax(-1)
        timed.append(time.perf_counter()-start)
    out.update(ce=float(loss(z,val)),median=statistics.median(timed),rounds=timed,wrong=int((ref!=val[:,1:]).sum()))
    if arm!='C':return out
    # Compare identical FPs and full branch outputs, only decisions are certified.
    timings=[]
    for _ in range(3):
        start=time.perf_counter()
        calls=flips=0
        pred=[]
        for s in val.split(16):
            a,c,r=gated(m,s[:,:-1])
            pred.append(a)
            calls+=c
            flips+=r
        p=torch.cat(pred).view_as(ref)
        timings.append(time.perf_counter()-start)
        assert torch.equal(p,ref)
    hist_calls=hist_flips=shared=both=0
    for x,y in histories():
        p,c,r=gated(m,x,True)
        hist_calls+=c
        hist_flips+=r
        assert torch.equal(p,logits(m,x,'C')[:,-1].argmax(-1))
        ids,w=slots(x,torch.arange(x.size(0))*x.size(1)+x.size(1)-1)
        a=m(x)[:,-1].argmax(-1)
        both+=int((a==ids[:,0]).sum())
        shared+=int(((a==ids[:,0])&(a!=y)).sum())
    return out,dict(median=statistics.median(timings),rounds=timings,calls=calls,revisions=flips,
       history_calls=hist_calls,history_revisions=hist_flips,agree=both,shared_wrong=shared,
       whole=out['whole'],incorrect=out['incorrect'],wrong=out['wrong'])
data={}
for seed in ([42,43,44] if __name__=='__main__' else []):
    row={}
    for arm in 'ABC':
        m,train=fit(seed,arm)
        ret=test(m,arm)
        if arm=='C':ret,row['D']=ret
        ret.update(train=train)
        row[arm]=ret
        print(seed,arm,ret)
    print('D',row['D'])
    data[seed]=row
if __name__=='__main__':Path('branches.json').write_text(json.dumps(data,indent=2))

