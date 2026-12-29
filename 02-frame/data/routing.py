import reflect as r, endpoint as e
import torch
k=r.F.normalize(r.g.T.contiguous())
for name,module in [('learned_control_reflection',r),('substituted_endpoint',e)]:
 for info,y in zip(r.j['per_seed'],module.forward(k,r.o,r.a,r.b,r.v,list(range(r.n))),strict=True):
  seed=info['seed']
  k_correct=int((y==r.v[r.trace]).all(1).sum())
  print(seed,name,k_correct)
  assert k_correct==(54 if module is r else 500)
import triples
