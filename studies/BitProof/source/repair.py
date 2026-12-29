from world import *
import json
def test(n,e):
    A=make(n)
    s=list(S); s[1]=(0,n//2)
    B=A[:,ids(s,n)]
    base=B[:,0]==B[:,1]
    amb,total,_=census(n,A,s)
    envelope=classify(A,amb,base)
    extra=(B[:,e[0]]==B[:,e[1]])
    return dict(n=n,total=total,before=envelope,after=classify(A,amb,base^extra),
                changed=int(extra.sum()),profiles=len(B))
def select():
    n=18;A=make(n)
    s=list(S); s[1]=(0,n//2)
    B=A[:,ids(s,n)]
    base=B[:,0]==B[:,1]
    amb=census(n,A,s)[0]
    bad={c:w for c,w in amb.items() if classify(A,{c:w},base)['unresolved']}
    assert len(bad)==72
    assert all(len(set(base[list(c)]))==1 and all(i>=36 and (i-36)//18%3==0 and i%3==0 for i in c) for c in bad)
    assert all(max(len(set(A[list(c),j])) for j in range(324))==3 for c in bad)
    attempts=[(classify(A,amb,base^(B[:,a]==B[:,b]))['unresolved'],[a,b]) for a,b in edges]
    e=min(attempts)[1]
    assert sum(cost==0 for cost,_ in attempts)==1
    return dict(edge=e,attempts=attempts)
if __name__=='__main__':
    selected,ms=timed(select)
    selected['selection_ms']=ms
    selected['transfer']=[test(n,selected['edge']) for n in (6,8,10,12,14,16,18,22,26,30)]
    print(json.dumps(selected,indent=2))
