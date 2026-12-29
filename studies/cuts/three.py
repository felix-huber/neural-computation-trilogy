from block import *
assert __debug__
_,va=corpus()
@torch.no_grad()
def evaluate(m):
    row={}
    for name,p in [('native',8),('top2',2),('mean',-1),('affine',-2),('off',0)]:
        logits=torch.cat([m(b[:,:-1],page=p) for b in va.split(16)])
        if p==8:ref=logits
        delta=(logits-ref).abs()
        row[name]=dict(ce=loss(logits,va).item(),mae=delta.mean().item(),peak=delta.max().item(),
                   flips=int((ref.argmax(2)!=logits.argmax(2)).sum()),correct=int((logits.argmax(2)==va[:,1:]).sum()))
    return row
res={}
for seed in (42,43,44):
    current=train(seed)
    res[seed]=evaluate(current.eval())
    print(seed,res[seed])
Path('three.json').write_text(json.dumps(res,indent=2))
