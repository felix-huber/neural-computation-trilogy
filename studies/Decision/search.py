import numpy as np
from itertools import product,combinations
rng=np.random.default_rng(515)
x=np.array([1,5,7,9])/16
a=np.tile(4*np.eye(4)+np.outer(x,x),(64,1,1))
for k,(i,j) in enumerate(combinations(range(4),2)):
    a[:,i,j]+=np.array(list(product([-1,1],repeat=6)))[:,k]
    a[:,j,i]=a[:,i,j]
w=np.linalg.solve(a,np.tile(x,(64,1))[:,:,None])[:,:,0]
values=np.concatenate([np.arange(8)/512]+[np.arange(8,16)*2.**(i-10) for i in range(1,16)])[:-1]
q=rng.integers(-32,33,size=(24000,4))
z=q@w.T
bins=np.sign(z)*np.searchsorted((values[1:]+values[:-1])/2,abs(z))
i,j=np.triu_indices(64,1)
packed=np.packbits(np.array([bins[:,l]==bins[:,r] for l,r in zip(i,j)]).T,axis=1)
masks=sorted((m.bit_count(),idx,m) for idx,b in enumerate(packed) for m in [int.from_bytes(b,"big")])
print(masks[0][0])
for (_,idx,m) in masks[:200]:
    found=[idx]
    for _,k,v in masks:
        if v&m==0:
            found.append(k)
            m|=v
            if len(found)==6:
                print(q[found], [len(set(b)) for b in bins[found]])
                raise SystemExit
raise ValueError("no panel")
