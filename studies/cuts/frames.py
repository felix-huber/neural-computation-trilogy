"""Run from TenTurns on Studio CPU via stdin, no writes. Paired frame shifts."""
import importlib.util,itertools,torch,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('exit_study','exit.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
rows=list(itertools.product(range(10),repeat=3))
cal=json.loads(Path('read.json').read_text())['contexts'][:10]
tr=[rows.index(tuple(r)) for r in cal]
te=[i for i in range(len(rows)) if i not in tr]
Y=torch.tensor([b for a,b,c in rows])
fmts=['{b}','({b})','(({b}))','((({b})))',' {b} ']
@torch.inference_mode()
def main():
    grids=[]
    for f in fmts:
        x=m.build(rows,f)
        grids.append(torch.cat([m.first(xx) for xx in x.split(100)]).double())
    out=[]
    seed=torch.Generator().manual_seed(91325)
    stats=[]
    def agreement(t,src):
        test=t[te]@W
        ref=t[tr]@W
        shifts=ref-(src-src.mean(0))@W
        base=(test-ref.mean(0)).argmax(1)
        choices=(test[None,:,:]-shifts[:,None,:]).argmax(2)
        keep=(choices==base).all(0)
        # A fixed table of all pairwise worst shifts. Ties use torch's first-index rule.
        J=torch.arange(10)
        tau=(shifts[:,:,None]-shifts[:,None,:]).amax(0)
        delta=test.gather(1,base[:,None])-test
        compact=((delta>tau[base])|((delta==tau[base])&(base[:,None]<=J))).all(1)
        assert torch.equal(keep,compact)
        return torch.tensor([keep.sum(),(keep&(base!=Y[te])).sum(),(keep&(base!=(Y[te]+1)%10)).sum()])
    votes=[]
    for j,t in enumerate(grids):
        source=torch.stack([v[tr] for i,v in enumerate(grids) if i!=j])
        h=source.flatten(0,1)
        mu=h.mean(0)
        W=torch.linalg.pinv(h-mu,rtol=1e-6)@(torch.eye(10,dtype=torch.double)-.1).repeat(4,1)
        def hits(z):
            return int(((z@W).argmax(1)==Y[te]).sum())
        raw=hits(t[te]-mu)
        votes.append(agreement(t,source.mean(0)))
        center=hits(t[te]-t[tr].mean(0))
        # Matching the same prompt in source and target cancels digit and context.
        single=[hits(t[te]-t[i]+source[:,b].mean(0)-mu) for b,i in enumerate(tr)]
        # Permute the target anchor, deliberately mispair it with the source.
        wrong=[hits(t[te]-t[tr[(b+1)%10]]+source[:,b].mean(0)-mu) for b in range(10)]
        # Sampling with replacement from the ten calibration rows. 100 trials per shift.
        score=t[te]@W
        pool=t[tr]@W
        def sim(weights):
            choices=torch.multinomial(torch.tensor(weights,dtype=torch.double),1000,True,generator=seed).view(100,10)
            pred=(score[None,:,:]-pool[choices].mean(1)[:,None,:]).argmax(-1)
            return int((pred==Y[te]).sum())
        stats.append([sim([1]*10),sim([9]+[1]*9)])
        # Center training and testing independently, compute one W on pooled contrasts.
        D=(source-source.mean(1,keepdim=True)).flatten(0,1)
        W=torch.linalg.pinv(D,rtol=1e-6)@(torch.eye(10,dtype=torch.double)-.1).repeat(4,1)
        contrast=hits(t[te]-t[tr].mean(0))
        one=[hits(t[te]-t[i]+source[:,b].mean(0)-mu) for b,i in enumerate(tr)]
        out.append([raw,center,single[0],sum(single),sum(wrong),contrast,one[0],sum(one)])
        print(fmts[j],out[-1],one)
    assert [z[0] for z in out]==[99,601,143,99,99]
    print('raw centered single0 singleALL wrongALL contrast one0 oneALL',torch.tensor(out).sum(0).tolist())
    print('uniform and skew per 495000',torch.tensor(stats).sum(0).tolist())
    print('stable, copy errors, successor errors',torch.stack(votes).sum(0).tolist())
    assert torch.stack(votes).sum(0).tolist()==[4520,0,4520]
    # Freeze all five source formats, fixed shift rule, never select on new surfaces.
    h=torch.stack([g[tr] for g in grids]).flatten(0,1)
    W=torch.linalg.pinv(h-h.mean(0),rtol=1e-6)@(torch.eye(10,dtype=torch.double)-.1).repeat(5,1)
    for expr,step in [('( {b} )',0),('(({b})) ',0),('(((({b}))))',0),('{b}+0',0),('{b}+1',1),('({b}+1)%10',1)]:
        x=m.build(rows,expr)
        t=torch.cat([m.first(xx) for xx in x.split(100)]).double()
        pred=((t[te]-t[tr].mean(0))@W).argmax(1)
        print('stable / errors for copy / errors for successor',agreement(t,h.view(5,10,-1).mean(0)).tolist())
        print('new',expr,'copy',int((pred==Y[te]).sum()),'target mod10',int((pred==(Y[te]+step)%10).sum()))
    print('compact guard matched explicit reference votes on',11*len(te),'cases')
main()
