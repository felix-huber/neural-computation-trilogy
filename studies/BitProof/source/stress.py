from world import *
import json
n=30
A=make(n)
s=list(S); s[1]=(0,15)
B=A[:,ids(s,n)]
def propose():
    i,j=np.triu_indices(len(B),1)
    distances=(B[i]!=B[j]).sum(1)
    assert distances.min()==3
    tight=distances==3
    i,j=i[tight],j[tight]
    result=[]
    for keep,move in product(range(7),range(2,7)):
        if keep==move: continue
        a,b=s[keep]
        for offset in (10,20):
            loc=(a,(b+offset)%n)
            if loc in s:continue
            val=A[:,loc[0]*n+loc[1]]
            if np.any((B[i,move]!=B[j,move])&(val[i]==val[j])):continue
            result.append((keep,move,loc))
    return result
def candidate_positions():
    q=s.copy(); q[4]=(0,10)
    z=A[:,ids(q[:6],n)]
    d=(z[:,None]!=z).sum(-1)
    assert d[np.triu_indices(len(z),1)].min()>=2
    i,j=np.where(np.triu(d==2,1))
    return np.flatnonzero((A[i]!=A[j]).all(0)).tolist()

def inspect(q):
    rows=A[:,ids(q,n)]
    tag=(rows[:,0]==rows[:,1])^(rows[:,0]==rows[:,4])
    d=(rows[:,None]!=rows).sum(-1)
    amb,total,_=census(n,A,q)
    bad={c:w for c,w in amb.items() if classify(A,{c:w},tag)['unresolved']}
    E=features(rows)
    same=[g for g in bad if np.all(E[list(g)]==E[g[0]])]
    return dict(addresses=q,cases=total,md=int(d[np.triu_indices(len(rows),1)].min()),
        **classify(A,amb,tag),bad_groups=len(bad),indistinguishable=len(same),
        witness=same[0] if same else None),bad

def run():
    original,_=inspect(s)
    q=s.copy();q[4]=(0,10)
    naive,_=inspect(q)
    candidates=candidate_positions()
    attempts=[]
    seen=[]
    for k in candidates:
        q=q[:6]+[divmod(k,n)]
        # A previous failing intersection survives when the final column
        # induces the same equality partition on that witness.
        if any(np.array_equal(A[list(g),k,None]==A[list(g),k],partition) for g,partition in seen):continue
        stats,bad=inspect(q)
        attempts.append(stats)
        if not bad:break
        for g in bad:
            if len(g)>=3:
                v=A[list(g),k]
                seen.append((g,v[:,None]==v))
                break
    return dict(original=original,one_other_move_with_distance_three=propose(),naive=naive,
                candidates=candidates,attempts=attempts)
if __name__=='__main__':print(json.dumps(run(),indent=2))
