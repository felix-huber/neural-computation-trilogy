"""Evaluate the teaching sets and audit the full-codebook constraint separately."""
from itertools import product,combinations
from collections import Counter
import json
from pathlib import Path
assert __debug__
S=((0,0),(0,1),(1,0),(1,1),(0,2),(1,2),(2,3))
def split(n,a,b,u,v):
    p=n//2
    hits=sum(x*y%n==(x+u)*(y+v)%n for x,y in product((a,a+p),(b,b+p)))
    if p%2:
        assert (hits==2)==((u%2 or v%2)==1 and (u*v+a*v+b*u)%p==0)
    return hits==2

def teaching(p):
    n=p*2
    tests=list(product(range(p),repeat=2))
    locs=[a for a in product(range(n),repeat=2) if a not in S]
    sets=[{k for k in locs if split(n,*x,*k)} for x in tests]
    winners=set.intersection(*sets)
    assert winners=={(0,p),(p,0),(p,p)}
    assert sets[0]&sets[p]&sets[1]==winners
    pair=sets[0]&sets[p+1]
    result=dict(p=p,all=sorted(winners),two=sorted(pair),single_min=min(map(len,sets)))
    if p==5:
        result.update(pair_hist=dict(Counter(len(a&b) for a,b in combinations(sets,2))),
          all_training_twenty=sum(set.intersection(*subset)==winners for subset in combinations(sets,20)))
        assert result['all_training_twenty']==53130
    return result

def distance_screen():
    def view(a,b,k):
        return tuple(((a+x+b+y,a+x-b-y,(a+x)*(b+y))[k])%10 for x,y in product(range(10),repeat=2))
    rows=sorted({view(a,b,k) for k,a,b in product(range(3),range(10),range(10))})
    assert len(rows)==120
    pairs=list(combinations(rows,2))
    result=[]
    for addr,j in product((5,50,55),range(1,7)):
        loc=[10*x+y for x,y in S]
        loc[j]=addr
        distances=[sum(a[t]!=b[t] for t in loc) for a,b in pairs]
        result.append([addr,j,min(distances),distances.count(min(distances))])
    assert [r[:2] for r in result if r[2]>=3]==[[5,1]]
    return result
def neural():
    evidence=json.loads(Path('source/learn.json').read_text())
    out={}
    for k in ('onehot','equality'):
        seeds={}
        for seed in [101,202,303,404,505]:
            def gather(fam):
                rows=[r for r in evidence['neural'] if r['features']==fam and r['seed']==seed and r['fold']>=0]
                assert sorted(r['fold'] for r in rows)==list(range(5))
                return [r['unseen_correct'] for r in sorted(rows,key=lambda x:x['fold'])]
            x,y=gather(k),gather('moved-'+k)
            seeds[seed]=[sum(x),sum(y),sum(y)-sum(x)]
        out[k]=seeds
    return out
if __name__=='__main__':
    print(json.dumps(dict(teaching=[teaching(p) for p in (5,7,9,11,13,15,21,25)],
          placement=distance_screen(),paired=neural()),indent=2))
