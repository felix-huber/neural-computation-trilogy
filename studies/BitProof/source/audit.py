from world import *
import json
def run(n,change):
    A=make(n)
    s=list(S)
    if change:s[1]=(0,n//2)
    B=A[:,ids(s,n)]
    d=(B[:,None]!=B).sum(-1)
    mn=int(d[np.triu_indices(len(B),1)].min())
    amb,nrows,h=census(n,A,s)
    tag=(B[:,0]==B[:,1]).astype(int)
    hist=Counter()
    for c,w in amb.items():
        for flag in (0,1):
            t=tuple(i for i in c if tag[i]==flag)
            if len(t)>=2:hist[len(t)]+=w
    return dict(n=n,changed=change,md=mn,nrows=nrows,lists=h,after=hist,
        no_tag=classify(A,amb,np.zeros(len(B))),same=classify(A,amb,tag),
        derivative=classify(A,amb,(B[:,0]-B[:,1])%2),
        reuse_seven=classify(A,amb,tag,ids(s,n)))
if __name__=='__main__':
    data=[run(n,c) for n in (6,8,10,12,14,16,18,22,26) for c in (False,True)]
    print(json.dumps(data,indent=2))
