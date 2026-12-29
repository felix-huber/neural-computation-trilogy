"""Python transcription of makeDefaultFamilyOutingEngine. Binary edits only.
Bit 0..5 = Grandma, Rain, Kids, Tight Budget, No Car, Late Start.
Output 0..3 = Museum, Castle, Park, Cafe. Earlier index wins ties.
Other semantics (stack, undo, cold restart) are test harness contracts.
"""
import json
from itertools import product, combinations
from collections import Counter

def scores(x, triple=True, penalty=True):
    g,r,k,b,n,l = ((x>>i)&1 for i in range(6))
    v = [62+14*r+9*g-5*k-18*b-12*l+14*g*r-28*g*r*l*triple,
         76-16*r+10*k-14*b-10*n-16*l-34*g*n-24*r*l,
         60+16*k-22*r+14*b+8*n-30*r*k+10*g*(1-r),
         50+12*g+10*r+14*l+10*b-18*k*l+22*g*r*l*triple]
    costs = [22+8*k+10*g,28+10*k+14*g,6+2*k,18+6*k+8*g]
    sl = [150-110*b-c for c in costs]
    return [s+d-120 if penalty and d<0 else s for s,d in zip(v,sl)]

def win(x, **kw):
    v = scores(x,**kw)
    return v.index(max(v))

def write(x,a):
    i,v = a
    return (x & ~(1<<i)) | (v<<i)

def apply(x,ops):
    for a in ops:
        x = write(x,a)
    return x

S = range(64)
A = list(product(range(6),range(2)))
W = [win(x) for x in S]
futures = sorted([[(i,v) for i,v in enumerate(row) if v!=2]
                  for row in product(range(3),repeat=6)],key=len)
profiles = [bytes(W[apply(x,f)] for f in futures) for x in S]
assert len(set(profiles)) == 64
rows = []
def record(question,n,**results):
    rows.append(dict(id=f"P{len(rows)+1:02d}",question=question,n=n,results=results))

pairs = list(combinations(S,2))
def witness(x,y):
    return next(f for f,u,v in zip(futures,profiles[x],profiles[y]) if u!=v)

d = Counter(len(witness(x,y)) for x,y in pairs)
x,y = next((x,y) for x,y in pairs if len(witness(x,y))==max(d))
f = witness(x,y)
record("How many assignments first distinguish two states?",len(pairs),
       shortest=dict(d),witness=[x,y,f,W[apply(x,f)],W[apply(y,f)]])

def loss(**kw):
    return dict(score_changes=sum(scores(x,**kw)!=scores(x) for x in S),
                winner_changes=sum(win(x,**kw)!=W[x] for x in S))
record("Can we drop the three-way terms or budget penalty?",64,
       no_triples=loss(triple=False),no_penalty=loss(penalty=False),
       neither=loss(triple=False,penalty=False),ties=sum(scores(x).count(max(scores(x)))>1 for x in S))

def transaction(x, *ops, broken=False):
    stack = []
    for op in ops:
        if op == "begin":
            stack.append(x)
        elif op == "abort":
            x = stack.pop()
        elif op == "release":
            stack.pop()
            if broken and stack:
                stack[-1] = x
        else:
            x = write(x,op)
    assert not stack
    return x

def errors(batch):
    pairs = list(batch)
    return dict(now=sum(W[x]!=W[y] for x,y in pairs),
                any_future_including_now=sum(profiles[x]!=profiles[y] for x,y in pairs))

def single(end,mutant):
    return errors((x if end=="abort" else write(x,a),
                   transaction(x,"begin",a,mutant)) for x,a in product(S,A))
record("Does abort restore clean behavior for both assignment signs?",64*12,
       snapshot=single("abort","abort"),leak=single("abort","release"))
record("Does release retain an edit despite temporary agreement?",64*12,
       snapshot=single("release","release"),erase_all=single("release","abort"))

def nested(inner,outer,broken):
    for x,a,b in product(S,A,A):
        keep = [] if outer=="abort" else [a]+([b] if inner=="release" else [])
        yield apply(x,keep),transaction(x,"begin",a,"begin",b,inner,outer,broken=broken)
ends = ["abort","release"]
record("Can inner release escape outer abort?",64*12**2*4,
       **{i+"_"+o:dict(stack=errors(nested(i,o,False)),leaky_release=errors(nested(i,o,True)))
          for i,o in product(ends,ends)})

def undo(same,fault):
    for x,a,b in product(S,A,A):
        i = a[0]
        if (i==b[0]) != same:
            continue
        z = apply(x,[a,b])
        restored = write(z,(i,(x>>i)&1))
        good = z if same else restored
        yield write(x,b),(restored if same else x) if fault else good

for same,label in [(False,"snapshot"),(True,"unconditional_restore")]:
    reference = list(undo(same,False))
    record("Can undo preserve a later "+("same" if same else "different")+"-field write?",
           len(reference),owner_aware=errors(reference),**{label:errors(undo(same,True))})

buckets = [[x for x in S if W[x]==y] for y in range(4)]
tag = [(W[x],buckets[W[x]].index(x)) for x in S]
record("Can a cold restart recover flags from a winner and an index?",64,
       bucket_sizes=list(map(len,buckets)),extra_bits=(max(map(len,buckets))-1).bit_length(),
       indexed=errors((x,buckets[y][i]) for x,(y,i) in enumerate(tag)),
       winner_only=errors((x,buckets[W[x]][0]) for x in S),
       six_bit=errors((x,int.from_bytes(bytes([x]),"little")&63) for x in S))

def omitted(i):
    edges = [(x,x|(1<<i)) for x in S if not (x>>i)&1]
    return dict(shortest=dict(Counter(len(witness(*edge)) for edge in edges)))
record("Which field can disappear unnoticed?",6*32,
       by_bit=[omitted(i) for i in range(6)])

def previous(x,y):
    ops = [(i,(y>>i)&1) for i in range(6)]
    z = x
    old = 0
    for a in ops:
        i = a[0]
        old |= z & (1<<i)
        z = write(z,a)
    assert z==y
    return old

def late(i):
    return errors((write(y,(i,(x>>i)&1)),write(y,(i,(packed>>i)&1)))
                  for (x,y),packed in cache.items())

cache = {(x,y):previous(x,y) for x,y in product(S,S)}
tested = [late(i) for i in range(6)]
profiles_per_current = [len({tuple(profiles[write(y,(i,(x>>i)&1))] for i in range(6))
                             for x in S}) for y in S]
record("What if one undo target is chosen only after all six fields were overwritten?",
       len(cache)*6,packed_by_field=tested,previous_classes_per_current=sorted(set(profiles_per_current)),
       no_prior=errors((write(y,(i,(x>>i)&1)),y) for x,y,i in product(S,S,range(6))))
assert len(rows)==10
print(json.dumps(dict(experiments=rows),indent=2,sort_keys=True))
