"""Exact integer checks with determinant-one, noncommuting affine maps."""
from itertools import product
from random import Random
import json
from pathlib import Path
assert __debug__
def mul(A,B):
    a,b,c,d=A
    e,f,g,h=B
    return (a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h)
def inv(A):
    a,b,c,d=A
    assert a*d-b*c==1
    return d,-b,-c,a
def act(A,x):
    a,b,c,d=A
    u,v=x
    return a*u+b*v,c*u+d*v
def plus(x,y):return x[0]+y[0],x[1]+y[1]
def diff(x,y):return x[0]-y[0],x[1]-y[1]
def check(seed):
    r=Random(seed+170)
    n=10
    A=[(1,r.choice([-1,1]),0,1) if i%2 else (1,0,r.choice([-1,1]),1) for i in range(n)]
    b=[(r.randrange(-8,9),r.randrange(-8,9)) for _ in A]
    def run(mask):
        x=(2,7)
        for i in range(n):
            if not (mask>>i)&1:x=plus(act(A[i],x),b[i])
        return x
    base=run(0)
    single=[diff(run(1<<j),base) for j in range(n)]
    U=(1,0,0,1)
    H=[]
    for a in reversed(A):
        H.insert(0,mul(mul(U,inv(a)),inv(U)))
        U=mul(U,a)
    bad=[0]*4
    for mask in range(1<<n):
        target=run(mask)
        edits=[i for i in range(n) if (mask>>i)&1]
        for j in range(4):
            delta=(0,0)
            for i in (reversed(edits) if j==3 else edits):
                mat=[H[i],inv(A[i]),(1,0,0,1),H[i]][j]
                delta=plus(act(mat,delta),single[i])
            bad[j]+=int(plus(base,delta)!=target)
    assert bad[0]==0
    return bad
out=[check(i) for i in range(64)]
totals=[sum(x) for x in zip(*out)]
assert all(totals[1:])
print(totals)
Path("algebra.json").write_text(json.dumps(dict(cases=64*1024,
      errors=dict(zip(["transport","local_inverse","addition","reversed"],totals)),runs=out),indent=2)+"\n")

