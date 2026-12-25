import numpy as np, math, json
from pathlib import Path
def w(k,n):
 z=1.959963984540054;p=k/n;a=p+z*z/2/n;b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
 return dict(k=k,n=n,ci95=[0 if not k else (a-b)/(1+z*z/n),1 if k==n else (a+b)/(1+z*z/n)])
d=json.loads(Path('standard.json').read_text())

z=dict(command='python3 ../controls/diagnostics.py',intervals='Wilson 95 descriptive',scope='Spectral normalization implemented and checked. Positive denominators. A zero reversal count can result from zero gains.')
for name,base in [('development','expanded'),('transfer','transfer')]:
 a=np.load('repeats/'+base+'.npz'); fits=d[name]['models']
 sv=[];changed=0
 for r in fits:
  x=a[r['id']+'_m']
  s=np.linalg.svd(x.astype('float64'),compute_uv=False)[:,0]
  sv.extend(s);changed+=int(np.sum(np.any((x/s[:,None,None]).astype('float32')!=x,axis=(1,2))))
 v=[r['arms']['spectral']['t95_ratio'] for r in fits]
 h=[r['arms']['orthogonal']['repeat_ratio'] for r in fits if r['arms']['orthogonal']['reversal']]
 z[name]=dict(sigma=[float(min(sv)),float(max(sv))],changed=w(changed,len(sv)),ties=w(v.count(1),len(v)),decreases=w(sum(p<1 for p in v),len(v)),orthogonal_reversal_min_repeat_ratio=min(h),orthogonal_at_least_10pct_loss_among_reversals=w(sum(p<=.9 for p in h),len(h)))
assert z==json.loads(Path(__file__).with_name('control.json').read_text())
print('Spectral norms, ties, losses and altered matrices match')
