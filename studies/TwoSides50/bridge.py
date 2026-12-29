"""Independent profile refinement, bit packing and the local price of a late undo."""
import json, io, contextlib, itertools, collections
from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()):
    import pocket

states = range(64)
bits = [1 << i for i in range(6)]
winner = pocket.W
table = bytes(sum(winner[x+i] << (2*i) for i in range(4)) for x in range(0,64,4))

def get(x):
    return table[x//4] >> (2*(x%4)) & 3

assert all(get(x^y) == pocket.win(x^y) for x in states for y in states)
assert [get(i) for i in (0,4,32,36,35)] == [1,1,3,2,3]

def index(seq):
    labels = {}
    return [labels.setdefault(a,len(labels)) for a in seq]

def pack(old, fields):
    return sum(bool(old & i)<<k for k,i in enumerate(fields))

def undo(x, tag, fields, i):
    if i not in fields:
        return x
    return (x & ~i) | (i if tag & (1<<fields.index(i)) else 0)

def inspect(kind):
    colors = winner
    rows = []
    for depth in range(7):
        if kind == 'toggle':
            moves = [[x^i for i in bits] for x in states]
            profiles = [tuple(winner[x^m] for m in states if bin(m).count("1") <= depth) for x in states]
        else:
            moves = [[pocket.write(x,a) for a in pocket.A] for x in states]
            profiles = [bytes(w for w,f in zip(p,pocket.futures) if len(f)<=depth) for p in pocket.profiles]
        assert index(profiles) == index(colors)
        hist = collections.Counter()
        checked = 0
        lost = 0
        for x in states:
            sensitive = [i for i in bits if colors[x] != colors[x^i]]
            signatures = [tuple(colors[(x & ~i)|(u & i)] for i in bits) for u in states]
            assert index(signatures) == index([tuple(u&i for i in sensitive) for u in states])
            for u,expected in zip(states,signatures):
                tag = pack(u,sensitive)
                assert 0 <= tag < 2**len(sensitive)
                assert tuple(colors[undo(x,tag,sensitive,i)] for i in bits) == expected
                checked += len(bits)
                if sensitive:
                    reduced = sensitive[:-1]
                    lost += tuple(colors[undo(x,pack(u,reduced),reduced,i)] for i in bits) != expected
            hist[len(sensitive)] += 1
        pairs = [(x,y) for x,y in itertools.combinations(states,2) if colors[x]==colors[y]]
        assert lost > 0
        rows.append(dict(depth=depth,classes=len(set(colors)),unresolved=len(pairs),
                         packed_profile_checks=checked,one_bit_deleted_bad_records=lost,
                         witness=pairs[:1],sensitivity=dict(hist),max_bits=max(hist),
                         sum_tags=sum(n*2**s for s,n in hist.items())))
        colors = index((colors[x],tuple(colors[z] for z in moves[x])) for x in states)
    return rows

out = dict(table_hex=table.hex(),toggle=inspect("toggle"),assign=inspect("assign"))
x,y = out['toggle'][2]['witness'][0]
out['three_edits'] = [[x,y,[get(x^m),get(y^m)]] for m in (0,1,3,35)]
assert [get(m) for m in (10,15)] == [3,3]
assert pocket.scores(35) == [59,20,38,108]
for d,row in enumerate(out["toggle"]):
    direct = collections.Counter()
    for x in states:
        radii = [min((bin(x^z).count("1") for z in states if get(z)!=get(z^i)),default=7)
                 for i in bits]
        direct[sum(r<=d for r in radii)] += 1
    assert dict(direct)==row["sensitivity"]
strings = collections.Counter(len(set(w)) for w in itertools.product(range(7),repeat=7))
out["population"] = {str(b):sum(n*b**j for j,n in strings.items()) / (7*b)**7 for b in (9,10)}
out["fourth_order"] = {}
for d in (6,8,9):
    f = lambda x:int((x&15)==15)
    sample = [x for x in range(1<<d) if bin(x).count("1")<=3]
    assert all(f(x)==0 for x in sample)
    out["fourth_order"][d] = dict(probed=len(sample),missed=sum(map(f,range(1<<d))))
print(json.dumps(out,indent=2,sort_keys=True))
