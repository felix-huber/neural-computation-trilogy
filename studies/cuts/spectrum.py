import numpy as np,json
from pathlib import Path
assert __debug__
blob=b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"
u=np.array(list(blob))
exp=np.arange(11,21)[:,None]
Z=u**exp
exact=u.astype(object)**exp
bad=(Z!=exact)
rng=np.random.default_rng(20261228)
def decide(X,m):
    features=np.fft.irfftn(X*np.gradient(np.gradient(X))).T[:,:3].ravel()[:57]
    return int(np.argmin(m@features))
x=rng.standard_normal(512)
try:decide(x,Z)
except Exception as e:multiaxis=type(e).__name__
else:multiaxis='allowed'
def run(signals):
    return [decide(X,Z) for X in signals]
signals=rng.normal(size=(500,16,16))
d=run(signals)
alt=[decide(X,exact.astype(float)) for X in signals]
rng2=[decide(-X,Z) for X in signals]
assert d==rng2
res=dict(nbytes=len(blob),dtype=str(Z.dtype),wrapped=int(bad.sum()),powers=bad.size,one_dimensional=multiaxis,
  label_changes=int(np.sum(np.array(d)!=alt)),n=len(d),sign_changes=int(np.sum(np.array(d)!=rng2)),hist=np.bincount(d,minlength=10).tolist())
print(res)
Path('spectrum.json').write_text(json.dumps(res,indent=2))

