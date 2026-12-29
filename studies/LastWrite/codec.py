"""Finite last-write queries. Public n, q keys, d values and k edits. Events are key*d+value."""
from functools import lru_cache
from math import comb
from collections import Counter

def compact(events,q,d,k):
    tails=[[] for _ in range(q)]
    for pos,x in enumerate(events):
        a,b=divmod(x,d)
        t=tails[a]
        t.insert(0,(pos,b))
        if len(t)>k:
            t[k:]=[(-1,t[k][1])]
    return tuple(map(tuple,tails))

def answer(record,edits,d):
    # The untimed fallback matters only after every newer write to its key was touched.
    out=[next(((i,b) for i,b in t if i not in edits),(-2,None)) for t in record]
    for i,x in edits.items():
        if x is not None:
            a,b=divmod(x,d)
            if i>out[a][0]:out[a]=(i,b)
    return tuple(b for _,b in out)

def stars(n,j):
    if n<0:return 0
    return comb(n+j-1,j-1) if j else int(n==0)

def pack_gaps(gaps):
    # Lexicographic rank of a weak composition.
    n=sum(gaps)
    r=0
    for j,x in zip(range(len(gaps),0,-1),gaps):
        r+=stars(n,j)-stars(n-x,j)
        n-=x
    return r

def open_gaps(n,j,r):
    while j:
        a,b=0,n+1
        while b-a>1:
            x=(a+b)//2
            if stars(n,j)-stars(n-x,j)<=r:a=x
            else:b=x
        r-=stars(n,j)-stars(n-a,j)
        yield a
        n-=a
        j-=1
    assert n==r==0

class Codec:
    def __init__(self,n,q,d,k):
        assert n>=1 and q>=1 and d>=2 and k>=1
        self.n,self.q,self.d,self.k=n,q,d,k
        self.start=(0,)*q
        self.groups=[]
        self.size=0
        for (i,j),m in sorted(self.count(self.start).items()):
            g=stars(n-i,j)
            if g:
                self.groups.append((i,j,m,g,self.size))
                self.size+=g*m
        self.bits=(self.size-1).bit_length()

    def free(self,s):
        return int(self.k+1 not in s and self.k+2 in s)

    def edges(self,s):
        k,d=self.k,self.d
        for a,t in enumerate(s):
            if t>=k:continue
            for b in (range(-1,d) if t==k-1 else [-1]):
                z=t+1+int(b>=0)
                yield (a,b),s[:a]+(z,)+s[a+1:],d
        if k+1 in s:
            a=s.index(k+1)
            yield None,s[:a]+(k+2,)+s[a+1:],1

    @lru_cache(None)
    def count(self,s):
        # Counts ignoring optional blanks. Quotient by permutations ONLY for counting.
        c=Counter()
        f=self.free(s)
        if self.k+1 not in s:c[0,f]=1
        children=Counter()
        for _,u,w in self.edges(s):children[tuple(sorted(u))]+=w
        for u,w in children.items():
            for (i,j),m in self.count(u).items():c[i+1,j+f]+=w*m
        return c

    def ways(self,s,i,j):
        return self.count(tuple(sorted(s)))[i,j]

    def encode(self,record):
        marks={p:(a,b) for a,t in enumerate(record) for p,b in t if p>=0}
        s=self.start
        path=[]
        gaps=[]
        pos=self.n-1
        while True:
            if self.free(s):
                stop=max((p for p in marks if p<=pos),default=-1)
                gaps.append(pos-stop)
                pos=stop
            if pos<0:break
            key=None
            digit=0
            if pos in marks:
                a,digit=marks[pos]
                t=record[a]
                key=(a,t[-1][1] if s[a]==self.k-1 and len(t)>self.k else -1)
            u=next(u for e,u,w in self.edges(s) if e==key)
            path.append((s,key,digit))
            s=u
            pos-=1
        i,j=len(path),len(gaps)
        _,_,_,g,base=next(t for t in self.groups if t[:2]==(i,j))
        r=0
        for s,key,digit in path:
            i-=1
            j-=self.free(s)
            for e,u,w in self.edges(s):
                m=self.ways(u,i,j)
                if e==key:
                    assert digit<w and m>0
                    r+=digit*m
                    break
                r+=w*m
        z=base+r*g+pack_gaps(gaps)
        assert 0<=z<self.size
        return z.to_bytes((self.bits+7)//8,'big')

    def decode(self,blob):
        z=int.from_bytes(blob,'big')
        if z>=self.size:raise ValueError('unused rank')
        i,j,_,g,base=next(t for t in reversed(self.groups) if t[-1]<=z)
        r,h=divmod(z-base,g)
        gaps=open_gaps(self.n-i,j,h)
        pos=self.n-1
        out=[[] for _ in self.start]
        s=self.start
        while True:
            if self.free(s):
                pos-=next(gaps)
                j-=1
            if not i:break
            i-=1
            for e,u,w in self.edges(s):
                m=self.ways(u,i,j)
                if r<w*m:
                    digit,r=divmod(r,m)
                    if e is not None:
                        a,b=e
                        out[a].append((pos,digit))
                        if b>=0:out[a].append((-1,b))
                    s=u
                    break
                r-=w*m
            else:raise AssertionError
            pos-=1
        assert pos==-1 and r==0 and j==0
        return tuple(map(tuple,out))

