"""Enumerate the two-save example. With --scan, check the actual CPU operator."""
from fractions import Fraction as F
from itertools import product
import sys

if not __debug__:
    raise RuntimeError("Run without -O")


def outcome(first, second, release, rollback):
    stack = []
    if first:
        stack.append("outer")
    if second:
        stack.append("inner")
    if release and stack:
        stack.pop()
    return stack.pop() if rollback and stack else "live"


def probability(p, q, r, release):
    total = F(0)
    for x, y, z in product((False, True), repeat=3):
        if outcome(x, y, release, z) == "outer":
            total += (p if x else 1-p)*(q if y else 1-q)*(r if z else 1-r)
    return total


grid = (F(0), F(1,20), F(1,2), F(19,20), F(1))
cases = list(product(grid, repeat=4))
for p, q, r, u in cases:
    yes, no = [probability(p,q,r,b) for b in (True, False)]
    assert yes == p*q*r and no == p*(1-q)*r
    assert yes-no == p*r*(2*q-1)
    assert u*yes + (1-u)*no == p*r*((1-q)+u*(2*q-1))
print(len(cases), "exact probability checks")


def scan():
    import torch
    import run_stateformer_125m_6arm_h100
    from spin_gemma4.hash_savepoint_ram import _hash_kolmogorov_d2_delta_scan
    # Write outer, push, write inner, push, write live, release, roll back, read.
    dtype = torch.float64
    p,q,r,u = torch.tensor([[float(x) for x in row] for row in cases],dtype=dtype).T
    u.requires_grad_()
    b = len(cases)
    gates = torch.zeros(b,8,4,dtype=dtype)
    gates[:,1,1],gates[:,3,1],gates[:,5,3],gates[:,6,2] = p,q,u,r
    gates[:,:,0] = 1-gates[:,:,1:].sum(-1)
    idx = torch.zeros(b,8,1,dtype=torch.long)
    key = torch.ones(b,8,1,1,dtype=dtype)
    taps = torch.zeros(b,8,1,3,dtype=dtype)
    taps[...,0] = 1
    value = torch.zeros(b,8,1,3,dtype=dtype)
    value[:,0,0,0],value[:,2,0,1],value[:,4,0,2] = 1,1,1
    reads, _ = _hash_kolmogorov_d2_delta_scan(
        idx.unsqueeze(-1).expand(-1,-1,-1,3),idx,key.unsqueeze(-1).expand(-1,-1,-1,3,-1),
        key,value,value.sum(-1),taps,gates,1)
    y = reads[:,-1,0,0]
    grad, = torch.autograd.grad(y.sum(),u)
    for name, actual, theory in (("read",y,p*r*((1-q)+u*(2*q-1))),
                                  ("derivative",grad,p*r*(2*q-1))):
        error = float((actual-theory).abs().max().detach())
        print(name, "max absolute error", error)
        assert error < 1e-12


if "--scan" in sys.argv:
    scan()
