import json
from itertools import product

if not __debug__:
    raise SystemExit("Assertions required")

D = 11
labels = range(3)
grid = [(a, b, D-a-b) for a in range(D+1) for b in range(D+1-a)]
rows = []


def emit(question, n, **results):
    rows.append(dict(id=f"G{len(rows)+1:02d}", question=question, n=n, results=results))


def winner(p):
    return p.index(max(p))


def margin(p):
    a, b, _ = sorted(p, reverse=True)
    return a-b


def certified(p, w=11, caps=(D,D,D)):
    j = winner(p)
    return all(w*(p[j]-p[i]) >= (20-w)*caps[i]+int(i<j) for i in labels if i != j)


def oracle(p, q, w=11):
    return max(labels, key=lambda i: w*p[i]+(20-w)*q[i])


def gated(p, q, stop, w=11):
    if stop:
        return winner(p)
    return winner(tuple(w*a+(20-w)*b for a,b in zip(p,q)))


def check(question, worlds, stop, fault, w=11):
    n = skips = wrong = bad_skips = bad = 0
    for p,q in worlds:
        target = oracle(p,q,w)
        n += 1
        s = stop(p)
        f = fault(p)
        skips += s
        bad_skips += f
        wrong += gated(p,q,s,w) != target
        bad += gated(p,q,f,w) != target
    assert 0 < skips <= n and wrong == 0 and bad > 0
    emit(question,n,certified_skips=skips,errors=wrong,control_skips=bad_skips,control_errors=bad)


def neighbors(p):
    return [r for r in grid if sum(abs(x-y) for x,y in zip(p,r)) == 2]


def stale(question, pairs):
    n = bad = safe = skips = 0
    for (p,cached),q in product(pairs,grid):
        assert certified(cached)
        n += 1
        bad += winner(cached) != oracle(p,q)
        safe += gated(p,q,certified(p)) != oracle(p,q)
        skips += certified(p)
    assert 0 < bad <= n and safe == 0
    emit(question,n,stale_errors=bad,rechecked_errors=safe,rechecked_skips=skips)


assert len(grid) == 78
for w in (11,19):
    assert all(certified(p,w) == all(oracle(p,q,w)==winner(p) for q in grid) for p in grid)
check("With 55/45 weights does a margin above 0.40 suffice?",product(grid,grid),
      certified,lambda p: 5*margin(p)>2*D)
check("Can a boundary tie always exit with lowest-index tie breaking?",
      product([p for p in grid if margin(p)==9],grid),certified,lambda p: margin(p)>=9)
check("With 95/5 weights can tied leaders skip too?",product(grid,grid),
      lambda p: certified(p,19),lambda p: True,19)
stale("Can an authorized one-unit transfer keep the old certificate if the cheap winner stays?",
      [(r,p) for p in grid if certified(p) for r in neighbors(p) if winner(r)==winner(p)])
stale("Can an unauthorized opposite-winner certificate survive a legitimate transfer?",
      [(r,u) for p in grid for r in neighbors(p) for u in grid
       if certified(u) and winner(u)!=winner(r)])
stale("Can rollback restore the prior scores but keep the abandoned exit flag on the same winner?",
      [(p,u) for p in grid if not certified(p) for u in grid
       if certified(u) and winner(u)==winner(p)])

def test_future_transfers(w):
    eligible = [p for p in grid if all(certified(r,w) and winner(r)==winner(p)
                                       for r in neighbors(p)+[p])]
    n = wrong = bad = skips = 0
    for p in grid:
        for r,q in product(neighbors(p)+[p],grid):
            target = oracle(r,q,w)
            n += 1
            skips += p in eligible
            wrong += (winner(p) if p in eligible else gated(r,q,False,w)) != target
            bad += certified(p,w) and winner(p)!=target
    assert 0 < len(eligible) < len(grid) and wrong==0 and bad>0
    emit("At 95/5 can one certificate cover every single mass transfer or no change?",n,
         robust_vectors=len(eligible),skips=skips,errors=wrong,present_only_errors=bad)

test_future_transfers(19)
early = [(p,q) for p,q in product(grid,grid) if certified(p)]
drift = sum(tuple(20*x for x in p)!=tuple(11*a+9*b for a,b in zip(p,q)) for p,q in early)
assert drift and all(winner(p)==oracle(p,q) for p,q in early)
emit("Does a certified winner also preserve the full distribution?",len(early),
     winner_errors=0,distribution_changes=drift)

edge = [q for q in grid if q[2]==0]
edge_stop = lambda p: certified(p,caps=(D,D,0))
assert all(edge_stop(p)==all(oracle(p,q)==winner(p) for q in edge) for p in grid)
assert sum(map(edge_stop,grid))>sum(map(certified,grid))
check("If the final option is excluded from refinement, is that certificate valid after restoring it?",
      product(grid,grid),certified,edge_stop)

profiles = {p:tuple(oracle(p,q) for q in grid) for p in grid}
current = set(map(winner,grid))
distinct = set(profiles.values())
assert len(current)<len(distinct)<len(grid)
assert all(profiles[p]!=profiles[r] or winner(p)==winner(r) for p,r in product(grid,grid))
emit("How many cheap-vector states support replacement of the refinement by any grid vector?",
     len(grid)**2,current_classes=len(current),editable_classes=len(distinct),
     current_bits=(len(current)-1).bit_length(),editable_bits=(len(distinct)-1).bit_length(),
     editable_and_current_classes=len({(winner(p),profiles[p]) for p in grid}))
assert len(rows)==10
print(json.dumps(dict(grid="All nonnegative triples summing to 11, divided by 11. Lowest index wins ties. One transfer moves 1/11 between coordinates. Synthetic integer arithmetic.",experiments=rows),indent=2))
