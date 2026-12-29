"""Finite-word check for the four-state rotation in Section 3."""
from math import atan, ceil, comb, exp, pi, tan
eta=.003
beta=atan(tan(eta)/3)
n=900
before=ceil(pi/(4*eta))
after=ceil(pi/(4*(eta+beta)))
assert (before,after)==(262,197)
def mass(offset):
    return sum(comb(n,k)*2**k for k in range(n+1) if abs((2*k-n)*eta-n*offset)<pi/4)
assert n*(eta+beta)<2*pi-pi/4
total=3**n
print("repeat",before,after,"random accuracy at 900 before",mass(0)/total,"after error",(total-mass(beta))/total)
assert 1000*mass(0)<85*total and 10**16*(total-mass(beta))<total
bound=2*exp(-2*(pi/4-n*abs(eta/3-beta))**2/(n*(2*eta)**2))
assert bound<1e-16
print("failure upper bound through step 900, pointwise",bound)
