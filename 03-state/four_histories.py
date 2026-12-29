"""Replay four matched histories on the checkpoint used by branch_replay.py.

Run with the same four arguments. The inference wrapper clones the full
recurrent state at each call. No query or predicted token enters another read.
"""
from pathlib import Path
import hashlib
import json
import random

# Each group of four varies the outer and inner values of x independently.
# Layout is A, B, C, D. Changing bit 0 exchanges outer, bit 1 inner.
EXCHANGES = {"original": 0, "sham": 0, "outer": 1, "inner": 2, "both": 3}
CUTS = ("initial", "edited", "quoted")


def cases(names):
    for i, x in enumerate(names[:16]):
        rng = random.Random(4200 + i)
        y = rng.choice([n for n in names if n != x])
        a, b, c, d, live, new = rng.sample(range(1, 8), 6)
        o, h, start = rng.sample(range(1, 8), 3)
        edits = [start]
        for _ in range(512):
            edits.append(rng.choice([v for v in range(1, 8) if v != edits[-1]]))
        for outer, inner in ((a,c), (b,c), (a,d), (b,d)):
            yield dict(x=x, y=y, outer=outer, inner=inner, live=live, new=new,
                       other_outer=o, other_inner=h, edits=edits)


def targets(case, cut):
    x = case["live"]
    y = case["edits"][0 if cut == "initial" else -1]
    outer = [case["outer"], case["other_outer"]]
    return [[x,y], [case["inner"], case["other_inner"]], outer, [x,y], outer]


def evaluate_text(groups, cut, freeze, fork, predict):
    """Evaluate an external model. Each predict call returns one decoded token.

    freeze(prefix) must cache the entire prefix without truncation. fork(cache)
    returns a private copy. predict(copy, suffix) takes unrestricted argmax.
    No internal intervention or forced action is assumed.
    """
    assert cut in CUTS and len(groups) == 64
    records = []
    for g in groups:
        x,y = g["x"],g["y"]
        def write(k,v):
            return f"set {k} = {v}\n"
        prefix = "".join(write(x,g[k])+write(y,g["other_"+k])+"savepoint\n"
                         for k in ("outer","inner"))
        prefix += write(x,g["live"])+write(y,g["edits"][0])
        if cut != "initial":
            prefix += "".join(write(y,v) for v in g["edits"][1:])
        if cut == "quoted":
            prefix += "quote: rollback\nquote: release\nquote: savepoint\n"
        frozen = freeze(prefix)
        rb = "rollback\n"
        reuse = "release\nsavepoint\n"+write(x,g["new"])+rb
        answers = []
        for ops in ("",rb,"release\n"+rb,reuse,reuse+rb):
            pair = [predict(fork(frozen),ops+f"# {key} =") for key in (x,y)]
            answers.append([{f" {v}":v for v in range(1,8)}.get(t,t) for t in pair])
        records.append(dict(case=g,answers=answers))
    return records, counts(records,cut,0)


def counts(rows, cut, mask):
    """Report each cell, each complete key, each history and each full quartet."""
    ok = []
    for i, row in enumerate(rows):
        expect = targets(rows[i ^ mask]["case"], cut)
        got = row["answers"]
        assert len(got) == 5 and all(len(pair) == 2 for pair in got)
        ok.append([[a == b for a,b in zip(p,q)] for p,q in zip(got,expect)])
    complete = [all(map(all, r)) for r in ok]
    return dict(by_read=[[sum(r[j][k] for r in ok) for k in range(2)] for j in range(5)],
                by_key=[sum(all(p[k] for p in r) for r in ok) for k in range(2)],
                histories=sum(complete),
                quartets=sum(all(complete[i:i+4]) for i in range(0,len(ok),4)))


def replay():
    import torch
    import branch_replay as br
    torch.set_num_threads(2)
    br.m.head.register_forward_pre_hook(lambda module,args: (args[0][:,-1:],))
    groups = list(cases(br.names))
    assert len(groups) == 64
    meta = dict(inputs=[hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (br.base,br.adapter,br.cache)],
                torch=str(torch.__version__), cases=groups)
    assert meta["inputs"] == json.loads((Path(__file__).parent / "evidence/paired.json").read_text())["inputs"]

    def encode(s):
        return br.tok.encode(s, add_special_tokens=False)

    def call(state, *lines):
        # Each line is a literal command or a batch of independently named edits.
        seq = [[] for _ in batch]
        actions = {}
        for line in lines:
            if isinstance(line,str):
                if line in ("savepoint\n","rollback\n","release\n"):
                    actions[len(seq[0])+len(encode(line))-2] = {
                        "savepoint\n":1,"rollback\n":2,"release\n":3}[line]
                line = [line]*len(batch)
            for s,l in zip(seq,line):
                s.extend(encode(l))
        assert len(set(map(len,seq))) == 1
        return br.run(torch.tensor(seq),state,policy,actions)

    def write(k,v):
        return [f"set {g[k]} = {g[v] if isinstance(v,str) else g['edits'][v]}\n" for g in batch]

    def read(s):
        return list(map(list,zip(*(call(s,[f"# {g[k]} =" for g in batch])[0] for k in ("x","y")))))

    def intervene(state, name):
        s = br.ev._clone_rec_state(state)
        for key, bit in (("M2_s0",2),("M2_s1",1)):
            if name == "sham" or EXCHANGES[name] & bit:
                m = state["ram"][key]
                s["ram"][key] = m[torch.arange(len(batch)) ^ (0 if name=="sham" else bit)].clone()
        return s

    def futures(s):
        released = call(s,"release\n")[1]
        reused = call(released,"savepoint\n",write("x","new"),"rollback\n")[1]
        return list(map(list,zip(read(s),read(call(s,"rollback\n")[1]),
                                 read(call(released,"rollback\n")[1]),
                                 read(reused),read(call(reused,"rollback\n")[1]))))

    meta["results"] = {}
    for policy in ("both","native","adapted"):
        results = {c:{k:[] for k in EXCHANGES} for c in CUTS}
        for offset in range(0,len(groups),16):
            batch = groups[offset:offset+16]
            state = call(None,write("x","outer"),write("y","other_outer"),"savepoint\n",
                         write("x","inner"),write("y","other_inner"),"savepoint\n",
                         write("x","live"),write("y",0))[1]
            for cut in CUTS:
                if cut == "edited":
                    for j in range(1,513,32):
                        state = call(state,*(write("y",i) for i in range(j,j+32)))[1]
                if cut == "quoted":
                    state = call(state,"quote: rollback\n","quote: release\n","quote: savepoint\n")[1]
                for name in EXCHANGES:
                    results[cut][name].extend(futures(intervene(state,name)))
                assert results[cut]["original"] == results[cut]["sham"]
                print(policy,offset,cut,flush=True)
        meta["results"][policy] = results
        for c in CUTS:
            print(c, counts([dict(case=g,answers=a) for g,a in zip(groups,results[c]["original"])],c,0),flush=True)
    with br.out.open("x") as f:
        json.dump(meta,f,separators=(",",":"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    import torch
    with torch.inference_mode():
        replay()

