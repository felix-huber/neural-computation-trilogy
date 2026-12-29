from block import *
assert __debug__
tr,val=corpus()
m=Model()
m.load_state_dict(torch.load('block42.pt',map_location='cpu',weights_only=True))
m.eval()
b=val[:3]
def grads(scan):
    m.zero_grad()
    y=m(b[:,:-1],scan=scan)
    loss(y,b).backward()
    return y.detach(),torch.cat([p.grad.flatten() for p in m.parameters()])
a,g=grads(True)
d,k=grads(False)
out=dict(logit_max=float(abs(a-d).max()),grad_max=float(abs(g-k).max()),grad_rel=float((g-k).norm()/g.norm()))
assert torch.allclose(a,d,atol=2e-5,rtol=1e-5) and out['grad_rel']<1e-4
modes=dict(dense=dict(),serial=dict(scan=True),top4=dict(page=4),top2=dict(page=2),top1=dict(page=1),uniform=dict(page=-1),no_pages=dict(page=0),no_context=dict(context=False),neither=dict(page=0,context=False))
@torch.no_grad()
def score():
    z={}
    for name,kw in modes.items():
        n=time.perf_counter()
        y=torch.cat([m(b[:,:-1],**kw) for b in val.split(16)])
        elapsed=time.perf_counter()-n
        if name=='dense':
            ref=y
            pred=ref.argmax(2)
        ce=loss(y,val).item()
        z[name]=dict(bytes=int(y.shape[0]*y.shape[1]),ce=ce,ppl=math.exp(ce),elapsed=elapsed,flips=int((pred!=y.argmax(2)).sum()),correct=int((y.argmax(2)==val[:,1:]).sum()),max_delta=float((y-ref).abs().max()))
        assert math.isfinite(ce)
    out['modes']=z
    print(json.dumps(out,indent=2))
    Path('compare.json').write_text(json.dumps(out,indent=2))
score()
