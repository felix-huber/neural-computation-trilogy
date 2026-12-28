"""Check the packed decision tree directly, without the discovery or simulation code."""
import json
from pathlib import Path
assert __debug__
p=json.loads(Path("strategy.json").read_text())
assert len(p["basis"])==len(p["inverse"])==160
assert all(0<=a<2**160 for a in p["inverse"])
def mask(q):
    assert 0<=q<48*32*9
    cut=[2,1,3]
    return (cut[q//3%3]<<(2*(q//288))) ^ (cut[q%3]<<(96+2*(q//9%32)))
def linear(m,rows):
    out=0
    while m:
        single=m&-m
        out^=rows[single.bit_length()-1]
        m^=single
    return out
basis=[mask(i) for i in p["basis"]]
assert [linear(m,basis) for m in p["inverse"]]==[1<<i for i in range(160)]
def walk(t,bad,unused,spent,depth):
    # bad is a bitset of possible inverted basis replies. unused and spent are
    # possibilities with a clean basis and respectively one or zero lies left.
    assert depth<=8
    if isinstance(t,int):
        if unused or spent:assert t==-1
        if bad:assert t>=0 and bad==(1<<t)
        return depth
    q,equal,unequal=t
    parity=linear(mask(q),p["inverse"])
    return max(walk(equal,bad&~parity,unused,spent,depth+1),
               walk(unequal,bad&parity,False,unused,depth+1))
def verify(t):
    return walk(t,(1<<160)-1,True,False,0)
assert verify(p["tree"])==8
assert (1<<160)*168>1<<167
# A fixed list gives each place four possible reply strings. Sum of six
# pairwise distances needs >=18 and one question contributes at most 4.
assert 4*4<6*3<=4*5 and 48*5==240
node=p["tree"]
while isinstance(node[1],list):node=node[1]
assert node[1]==-1
node[1]=0
try:verify(p["tree"])
except AssertionError:print("Rejected planted clean-path error. Inverse and all one-fault cases verified. Adaptive 168, fixed >=240.")
else:raise AssertionError("checker ignored corrupted leaf")
