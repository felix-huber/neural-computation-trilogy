"""What if Undo may expose any prefix, and edit applies to the penultimate event?"""
from itertools import product
from math import comb
from pathlib import Path
from verify import replay
import json

def count(n,q,d):
    # First event necessarily populates a key. Then i additional keys.
    if not n:return 1
    b=d-1
    powers=[(d+j*b)**(n-1) for j in range(q)]
    total=0
    for i in range(q):
        diff=sum((-1)**(i-j)*comb(i,j)*powers[j] for j in range(i+1))
        v,r=divmod(q*d*comb(q-1,i)*d**i*diff,b**i)
        assert not r
        total+=v
    return total

def recover(xs,q,d):
    ans=[]
    for i in range(len(xs)):
        y=replay(xs[:i+1],{},q,d)
        if i==0:
            a=next(j for j,v in enumerate(y) if v is not None)
        else:
            hits=[]
            for j,v in enumerate(y):
                if v is None:continue
                probe=replay(xs[:i+1],{i-1:j*d+(v+1)%d},q,d)
                if probe[j]==v:hits.append(j)
            a,=hits
        ans.append(a*d+y[a])
    return tuple(ans)

def verify(q,d,n):
    paths=set()
    for xs in product(range(q*d),repeat=n):
        assert recover(xs,q,d)==xs
        paths.add(tuple(replay(xs[:i+1],{},q,d) for i in range(n)))
    assert len(paths)==count(n,q,d)
    return dict(q=q,d=d,n=n,rewind=len(paths),corrected=(q*d)**n)

if __name__=='__main__':
    assert __debug__
    small=[verify(*p) for p in [(1,3,4),(2,2,6),(3,2,5),(2,3,5)]]
    x,y=(0,10,0),(0,10,10)
    assert all(replay(x[:i],{},2,10)==replay(y[:i],{},2,10) for i in range(4))
    assert replay(x,{1:1},2,10)!=replay(y,{1:1},2,10)
    n=2**20
    # q=digit addresses, d=10 digits. Every nonempty subset of keys is reachable.
    r=dict(small=small,n=n,current=(11**7-2).bit_length(),
           rewind=(count(n,7,10)-1).bit_length(),corrected=(70**n-1).bit_length())
    p=Path('rewind.json')
    if p.exists():assert r==json.loads(p.read_text())
    else:p.write_text(json.dumps(r,indent=2)+'\n')
    print(r)

