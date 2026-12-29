from fractions import Fraction as Q
from itertools import combinations, product
from collections import Counter
from bisect import bisect_left
assert __debug__
x=[Q(i,16) for i in [1,5,7,9]]
queries=[[-29,-29,-22,32],[24,8,-29,15],[30,30,-14,-10],[31,-20,9,0],[-28,0,7,-1],[2,15,-14,4]]
def det(a):
    if not a:return 1
    return sum((-1)**i*v*det([r[:i]+r[i+1:] for r in a[1:]]) for i,v in enumerate(a[0]))
def solve(sig):
    a=[[4*(i==j)+x[i]*x[j] for j in range(4)] for i in range(4)]
    for (i,j),s in zip(combinations(range(4),2),sig):
        a[i][j]+=s
        a[j][i]+=s
    d=det(a)
    w=[det([r[:i]+[t]+r[i+1:] for r,t in zip(a,x)])/d for i in range(4)]
    assert [dot(r,w) for r in a]==x
    return w
def dot(q,w):return sum(u*v for u,v in zip(q,w))
def positive(i):
    e,f=divmod(i,8)
    return Q(f,512) if not e else (8+f)*Q(2)**(e-10)
grid=[positive(i) for i in range(127)]
assert grid[-1]==448 and grid[1]==Q(1,512)
def fp8(t):
    j=bisect_left(grid,abs(t))
    assert j<len(grid)
    u=min({max(j-1,0),j},key=lambda i:(abs(grid[i]-abs(t)),i%2))
    return -u if t<0 else u
weights=[solve(s) for s in product([-1,1],repeat=6)]
answers=[dot(x,w) for w in weights]
assert len(set(answers))==64 and len(set(map(fp8,answers)))==15
words=[tuple(fp8(dot(q,w)) for q in queries) for w in weights]
def distances(words):
    return Counter(sum(a!=b for a,b in zip(u,v)) for u,v in combinations(words,2))
d=distances(words)
assert sum(d.values())==2016 and min(d)==5
for i in range(6):
    assert min(distances([w[:i]+w[i+1:] for w in words]))<5
assert min(distances([(w[0],)*6 for w in words]))==0
print("distinct by coordinate",[len(set(z)) for z in zip(*words)],"pair distances",dict(d))
