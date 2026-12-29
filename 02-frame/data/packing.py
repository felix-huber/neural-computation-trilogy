import itertools,json
from four import torch, NativeZeroDecayGaugeAttention,root,rounded,pairs
z=json.loads((root/'packing.json').read_text())
ids=torch.arange(4)
programs=torch.tensor(list(itertools.product(range(8),repeat=4)))
ops=torch.cat([ids.expand(len(programs),4),programs],dim=1)
targets=ids.expand(len(ops),4).clone()
for t in range(4,8):
 for op in range(8):
  mask=ops[:,t]==op
  if op<4:targets[mask,op]=t
  else:
   i,j=pairs[op-4]
   targets[mask,i],targets[mask,j]=targets[mask,j].clone(),targets[mask,i].clone()
v=torch.eye(8).expand(len(ops),8,8)
for seed,r in z.items():
 sd=torch.load(root/f'native_zero_decay_seed{seed}.pt',map_location='cpu',weights_only=True)
 m=NativeZeroDecayGaugeAttention().eval()
 m.load_state_dict(sd);target=m.op_mats()[0]
 for a in ('standard','calibrated'):
  cal=a=='calibrated';d,count=rounded(sd,preserve=cal);factors={}
  m.load_state_dict(d)
  if cal:
   for op in range(8):
    if torch.equal(target[op],m.op_mats()[0][op]):continue
    name='skew_pos' if d['sign_alpha'][op]>=0 else 'skew_neg'
    for off in sorted(range(-500,501),key=abs):
     tmp,_=rounded(sd,1+off/1000);d[name][op]=tmp[name][op];m.load_state_dict(d)
     if torch.equal(target[op],m.op_mats()[0][op]):
      factors[name,op]=1+off/1000;break
  decoded,count=rounded(sd,preserve=cal,factors=factors)
  assert count==143
  m.load_state_dict(decoded)
  assert [i for i in range(8) if not torch.equal(target[i],m.op_mats()[0][i])]==([2,6] if seed=='29' and not cal else [])
  assert factors==({('skew_neg',2):1.037} if seed=='29' and cal else {})
  pred=torch.stack([m.forward_parallel(ops,v,torch.full((len(ops),),i))[0] for i in range(4)],1)
  exact=(pred==torch.eye(8)[targets]).all(-1)
  assert r[a]==dict(correct=int(exact.sum()),errors=int((~exact).sum()),n=exact.numel(),whole=int(exact.all(-1).sum()))
  print(seed,a,r[a])
