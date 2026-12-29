import json
from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product

assert __debug__
axes = range(4)
pairs = list(combinations(axes, 2))
worlds = list(product((-1, 1), repeat=6))
x = (1, 5, 7, 9)
probes = [(15, 14, -16, 7), (11, 13, -16, 1), (13, 12, -10, -1),
          (-16, 3, -10, 4), (-15, 1, 16, -14), (-15, 9, 5, -9), (13, -15, 6, 0)]
levels = [F(i, 512) if i < 8 else (8 + i % 8) * F(2)**(i // 8 - 10) for i in range(127)]
rows = []


def report(question, n, **results):
    rows.append(dict(id=f"L{len(rows)+1:02d}", question=question, n=n, results=results))


def quant(z):
    v = abs(z)
    i = bisect_left(levels, v)
    assert 0 <= i < len(levels)
    k = min([max(0, i-1), i], key=lambda j: (abs(v-levels[j]), j % 2))
    return k if z >= 0 else -k


def precision(s):
    return tuple(tuple(4 if i == j else s[pairs.index(tuple(sorted((i, j))))]
                       for j in axes) for i in axes)


def update(a, v, polarity=1):
    return tuple(tuple(a[i][j] + polarity*v[i]*v[j] for j in axes) for i in axes)


def solve(a, b):
    m = [list(map(F, a[i])) + [F(b[i])] for i in axes]
    for i in axes:
        m[i] = [v / m[i][i] for v in m[i]]
        for j in axes:
            if j != i:
                m[j] = [p - m[j][i]*q for p, q in zip(m[j], m[i])]
    w = tuple(r[-1] for r in m)
    assert all(dot(a[i], w) == b[i] for i in axes)
    return w


def dot(u, v):
    return sum(a*b for a, b in zip(u, v))


def learn(a):
    u = solve(a, x)
    w = tuple(16*z/(256+dot(u, x)) for z in u)
    assert all(dot(a[i], w) + x[i]*dot(x, w)/256 == F(x[i], 16) for i in axes)
    return w


def read(w):
    return tuple(quant(dot(q, w)/16) for q in probes)


def d(a, b):
    return sum(u != v for u, v in zip(a, b))


def decode(word):
    hits = [i for i, b in enumerate(book) if d(word, b) <= 2]
    return hits[0] if len(hits) == 1 else -1


def corrupt(a, b, positions):
    return tuple(v if i in positions else u for i, (u, v) in enumerate(zip(a, b)))


matrices = list(map(precision, worlds))
weights = list(map(learn, matrices))
book = list(map(read, weights))
allpairs = list(combinations(range(64), 2))
differences = [tuple(k for k in range(7) if book[i][k] != book[j][k]) for i,j in allpairs]
single = [quant(dot(x,w)/16) for w in weights]
blind = [z for z,(i,j) in enumerate(allpairs) if single[i] == single[j]]
assert len(set(single)) == 15
report("Can a second projection split every pair that repeats of the original probe confuse?",
       len(blind), best_single_split=max(sum(k in differences[z] for z in blind) for k in range(7)),
       first_two_split=sum(any(k in differences[z] for k in (0,1)) for z in blind),
       repeated_original_split=0)

cuts = [min(sum(k in diff for k in choice) for diff in differences)
        for choice in combinations(range(7),6)]
assert min(cuts) == 5 and min(map(len,differences)) == 6
report("May any one probe be erased with its index known while correcting two substitutions?",
       len(cuts)*len(allpairs), deletion_distances=cuts, full_distance=min(map(len,differences)))

def stop(y):
    return next(k for k in range(1,len(y)+1) if decode(y[:k]) >= 0)


cost = Counter()
for i, a in enumerate(book):
    for loc in combinations(range(6),2):
        y = corrupt(a[:6], (126,)*6, loc)
        k = stop(y)
        assert decode(y[:k]) == i
        cost[k] += 1
report("How many reads buy uniqueness when two symbols become valid outliers?",sum(cost.values()),
       reads=dict(cost), clean_reads=dict(Counter(stop(a) for a in book)), replacement=126)

attacks = []
for (i,j),diff in zip(allpairs, differences):
    loc = [k for k in diff if k<6]
    if len(loc)==5:
        for src,dst in [(i,j),(j,i)]:
            for idx in combinations(loc,3):
                attacks.append((src,dst,corrupt(book[src],book[dst],idx)))
wrong = sum(decode(y[:6])==j for _,j,y in attacks)
refused = sum(decode(y)<0 for _,_,y in attacks)
assert wrong == refused == len(attacks) > 0
report("Can an attacker force a six-read miscorrection that a seventh read detects?",
       len(attacks), six_wrong=wrong, seven_refused=refused)

def safe(y):
    for k in range(1,8):
        candidate = decode(y[:k])
        if candidate >= 0 and all(d(y[:k],b)>3 for j,b in enumerate(book) if j!=candidate):
            return k,candidate
    return 7,-1


selected = [safe(y)[1] for _,_,y in attacks]
assert set(selected)=={-1}
report("Does requiring every rival outside radius three prevent premature commitments?",
       len(attacks), guarded_refusals=selected.count(-1),
       radius_two_only_wrong=sum(decode(y[:stop(y)]) != i for i,_,y in attacks),
       clean_guarded_reads=dict(Counter(safe(a)[0] for a in book)))

def edge(k,sgn):
    i,j = pairs[k]
    return tuple(int(h==i)+sgn*int(h==j) for h in axes)


reference = Counter()
faults = Counter()
for i,s in enumerate(worlds):
    for k in range(6):
        old,new = edge(k,s[k]),edge(k,-s[k])
        a = matrices[i]
        branch = update(update(a,old,-1),new)
        j = i ^ (1<<(5-k))
        assert branch == matrices[j]
        restored = update(update(branch,new,-1),old)
        reference["commit_correct"] += decode(read(learn(branch))) == j
        reference["abort_correct"] += decode(read(learn(restored))) == i
        reference["zero_rhs_identical"] += solve(a,[0]*4)==solve(branch,[0]*4)
        reference["stale_precision_wrong_accept"] += decode(read(learn(branch))) == j != i
        reference["original_fp8_silent_after_lesson"] += single[i]==single[j]
        inserted = update(a,new)
        idx = decode(read(learn(inserted)))
        faults["refused" if idx<0 else "correct_id" if idx==i else "wrong_id"] += 1
        faults["changed_exact_weights"] += learn(inserted)!=weights[i]
assert reference["commit_correct"]==reference["abort_correct"]==384
report("Can the same zero-label feature replacement be committed or undone before a shared lesson?",
       384, **reference)
report("Does a leaked extra zero-label feature always force codebook refusal?",384, **faults)

independent = Counter()
for i,s in enumerate(worlds):
    for k,h in product(range(6), repeat=2):
        if k==h:
            continue
        def flip(a,l):
            return update(update(a,edge(l,s[l]),-1),edge(l,-s[l]))
        a = matrices[i]
        both = flip(flip(a,k),h)
        result = update(update(both,edge(k,-s[k]),-1),edge(k,s[k]))
        oracle = i ^ (1<<(5-h))
        assert result==matrices[oracle]
        independent["selective_exact"] += result==matrices[oracle]
        independent["whole_reset_wrong"] += decode(book[i])!=oracle
        independent["retain_both_wrong"] += decode(book[i^(1<<(5-h))^(1<<(5-k))])!=oracle
report("Can deleting a superseded replacement preserve every independent later replacement?",
       64*6*5, **independent)

partner = lambda i:i^32
costs = Counter()
for i, a in enumerate(book):
    b = book[partner(i)]
    for loc in combinations(range(7),2):
        y = corrupt(a,b,loc)
        j = decode(y)
        costs["read_fault_repaired"] += j==i
        costs["same_fault_after_stale_source_wrong"] += decode(corrupt(b,a,loc))==partner(i)
assert min(costs.values())==64*21
report("Can opposing read errors repair an unrevoked first-coordinate replacement?",
       64*21, **costs)

prefixes = Counter()
for i,a in enumerate(book):
    b = book[partner(i)]
    for cut in range(8):
        j = decode(b[:cut]+a[cut:])
        prefixes[f"{cut}_stale_"+("refuse" if j<0 else "clean" if j==i else "wrong")] += 1
report("What if cached readings straddle rollback of a sign replacement?",
       64*8,outcomes=dict(prefixes))
assert len(rows)==10
print(json.dumps(dict(experiments=rows),indent=2,sort_keys=True))
