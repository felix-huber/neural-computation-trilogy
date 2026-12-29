import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from itertools import combinations,product
from collections import Counter
import time
assert __debug__
S=((0,0),(0,1),(1,0),(1,1),(0,2),(1,2),(2,3))
edges=list(combinations(range(7),2))
def make(n):
    u,v=np.indices((n,n)).reshape(2,-1)
    a,b=u[:,None],v[:,None]
    t=np.arange(n)[:,None]
    return np.vstack((t+u+v,t+u-v,(a+u)*(b+v)))%n
def ids(S,n):return [a*n+b for a,b in S]
def groups(n):
    p=n//2
    return np.array([[(a+u)*n+b+v+2*n for u,v in product((0,p),repeat=2)]
        for a,b in product(range(p),repeat=2)])
def design(n,g):
    A=make(n)
    found=[]
    total=good=0
    for new in product(range(n),repeat=2):
        if new in S:continue
        eq=A[:,0]==A[:,new[0]*n+new[1]]
        balanced=np.all(eq[g].sum(axis=1)==2)
        for i in range(1,7):
            total+=1
            if not balanced:continue
            good+=1
            s=list(S); s[i]=new
            z=A[:,ids(s,n)]
            diff=(z[:,None]!=z).sum(-1)
            if np.min(diff[np.triu_indices(len(z),1)])>=3:
                found.append([i,*new])
    return dict(tried=total,balanced=good,found=found)
def census(n,A,s):
    # All words within Hamming radius two; first count exact incidences.
    B=A[:,ids(s,n)]
    sets=np.array([np.zeros(7,dtype=int)]+[np.bincount(js,weights=vs,minlength=7).astype(int)
      for size in (1,2) for js in combinations(range(7),size) for vs in product(range(1,n),repeat=size)])
    codes=np.stack([((row+sets)%n)@(n**np.arange(7)) for row in B]).ravel()
    perm=np.argsort(codes)
    y=codes[perm]
    loc=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    counts=np.diff(loc)
    groups=Counter()
    for i in np.flatnonzero(counts>1):
        cand=tuple(sorted(map(int,perm[loc[i]:loc[i+1]]//len(sets))))
        groups[cand]+=1
    assert len(sets)==1+7*(n-1)+21*(n-1)**2
    assert (counts==1).sum()+sum(len(c)*w for c,w in groups.items())==len(codes)
    return groups,len(codes),dict(Counter(map(int,counts)))
def classify(A,amb,t,menu=None):
    questions=fail=0
    for g,w in amb.items():
        for v in (0,1):
            part=[i for i in g if t[i]==v]
            if len(part)<2:continue
            a=A[part]
            if menu is not None:a=a[:,menu]
            if np.any(np.all(np.diff(np.sort(a,axis=0),axis=0)!=0,axis=0)):questions+=len(part)*w
            else:fail+=len(part)*w
    return dict(reads=questions,unresolved=fail)
def features(B):
    a,b=zip(*edges)
    return (B[:,a]==B[:,b]).astype(np.int32)
def score(B,g,mask):
    return int(np.sum((features(B)@mask%2)[g].sum(1)==2))
def timed(fn):
    start=time.perf_counter_ns()
    y=fn()
    return y,(time.perf_counter_ns()-start)/1e6
