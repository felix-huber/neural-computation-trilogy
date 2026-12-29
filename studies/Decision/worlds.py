from pathlib import Path
from itertools import product
from math import comb
from collections import Counter
import json
assert __debug__
table=bytes([5,5,250,250,10,10,250,250,255,202,254,250,250,202,250,250])
def win(m):
    return table[m>>2]>>(2*(m%4))&3
def score(m,swift=True,penalize=True):
    g,r,k,b,n,l=[m>>i&1 for i in range(6)]
    scores=[62+14*r+9*g-5*k-18*b-12*l+14*g*r,76-16*r+10*k-14*b-10*n-16*l-34*g*n-24*r*l,60+16*k-22*r+14*b+8*n+10*g*(1-r)-30*r*k,50+12*g+10*r+14*l+10*b-18*k*l]
    if swift:
        scores[0]-=28*g*r*l
        scores[3]+=22*g*r*l
    if penalize:
        for i,price in enumerate([22+8*k+10*g,28+10*k+14*g,6+2*k,18+6*k+8*g]):
            slack=150-110*b-price
            scores[i]+=slack-120 if slack<0 else 0
    return scores
def direct(m,swift=True,penalize=True):
    scores=score(m,swift,penalize)
    return scores.index(max(scores))
W=range(64)
ref=[direct(i) for i in W]
assert ref==[win(i) for i in W]==[direct(i,True,False) for i in W]
assert [i for i in W if ref[i]!=direct(i,False,False)]==[35,39,51,55]
assert [win(i) for i in [0,4,32,36]]==[1,1,3,2]
assert min(i.bit_count() for i in W if win(10^i)!=win(15^i))==3
assert [win(10^35),win(15^35)]==[3,2]
colors=ref
counts=[]
for h in range(7):
    profiles=[tuple(win(i^m) for m in W if m.bit_count()<=h) for i in W]
    assert all((colors[i]==colors[j])==(profiles[i]==profiles[j]) for i,j in product(W,repeat=2))
    counts.append(len(set(colors)))
    nxt=[(colors[i],*(colors[i^(1<<j)] for j in range(6))) for i in W]
    mapping={row:i for i,row in enumerate(sorted(set(nxt)))}
    colors=[mapping[row] for row in nxt]
assert counts==[4,28,57,64,64,64,64]
print("classes",counts)
class Session:
    def __init__(self,m):
        self.live=m
        self.stack=[]
    def save(self):self.stack.append(self.live)
    def finish(self,commit):
        start=self.stack.pop()
        if not commit:self.live=start
    def write(self,i,allowed=True):
        if allowed:self.live^=1<<i
def read_all(m):
    return tuple(win(m^mask) for mask in W)
expected=[tuple(ref[m^t] for t in W) for m in W]
fail=Counter()
n=0
for m,i,j in product(W,range(6),range(6)):
    for mode in ["rollback","reject","selective","commit"]:
        a=Session(m)
        a.save()
        a.save()
        a.write(i,mode!="reject")
        a.finish(True)
        a.write(j)
        a.finish(mode!="rollback")
        if mode=="selective":a.write(i)
        target={"rollback":m,"reject":m^(1<<j),"selective":m^(1<<j),"commit":m^(1<<i)^(1<<j)}[mode]
        restored=int.from_bytes(bytes([a.live]),"big")
        assert not a.stack and read_all(restored)==expected[target]
        n+=64
        fail[mode]+=read_all(m)!=expected[target]
assert n==589824 and fail["rollback"]==0 and fail["commit"]==1920
print("host transaction comparisons",n,"reset-to-start control, failed profiles",dict(fail))
p=[.70,.25,.05]
q=[0,1,0]
f=[.55*a+.45*b for a,b in zip(p,q)]
assert p[0]-p[1]>.40 and f[1]>f[0]
print("margin witness",f)
