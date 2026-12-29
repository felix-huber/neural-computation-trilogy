"""Independent snapshot oracle and optional DeltaStack storage control.

The latter uses upstream naive_interleave, hard supplied actions, one head,
a hand-coded two-key store and explicit readout. It is not a trained model.
"""
import argparse
import json
from pathlib import Path
import subprocess
from four_histories import CUTS, EXCHANGES, cases, counts, targets, evaluate_text

REV = "992633f5e52e2be74c00d55401cd9e90ccdac70e"
SOURCE = "fla-latest/fla/ops/deltastack/naive_interleave.py"


def oracle(case, cut, donor, mask, ignore_release=False):
    live, frames = {}, []
    x, y = case["x"], case["y"]
    for a,b in (("outer","other_outer"), ("inner","other_inner")):
        live.update({x:case[a],y:case[b]})
        frames.append(live.copy())
    live.update({x:case["live"], y:case["edits"][0]})
    if cut != "initial":
        for v in case["edits"][1:]:
            live[y] = v
    # Quoted operations are inert by specification.
    for i, key in enumerate(("outer","inner")):
        if mask & (1 << i):
            frames[i] = {x:donor[key],y:donor["other_"+key]}

    def fork(*actions):
        m, stack = live.copy(), frames.copy()
        for op in actions:
            if op == "release":
                if not ignore_release:
                    stack.pop()
            elif op == "rollback":
                m = stack.pop().copy()
            elif op == "push":
                stack.append(m.copy())
            elif op == "write":
                m[x] = case["new"]
            else:
                raise ValueError(op)
        return [m[x],m[y]]
    reuse = ("release","push","write","rollback")
    assert fork(*reuse[:-1])[0] == case["new"]
    return [fork(),fork("rollback"),fork("release","rollback"),fork(*reuse),
            fork(*reuse,"rollback")]


def snapshot(lines, live=None, frames=None):
    """Execute the same plain text available to a model."""
    if live is None:
        live, frames = {}, []
    for line in lines.splitlines():
        if line.startswith("quote: "):
            continue
        if line.startswith("set "):
            _,key,eq,value = line.split()
            assert eq == "="
            live[key] = value
        elif line == "savepoint":
            frames.append(live.copy())
        elif line == "rollback":
            live = frames.pop()
        elif line == "release":
            frames.pop()
        else:
            marker,key,eq = line.split()
            assert marker == "#" and eq == "="
            return " "+live[key]
    return live,frames


def audit(data):
    from copy import deepcopy
    groups = data["cases"]
    names = [g["x"] for g in groups[::4]]
    assert len(set(names)) == 16 and groups == list(cases(names))
    assert set(data["results"]) == {"native","adapted","both"}
    out = {}
    for c in CUTS:
        _, control = evaluate_text(groups,c,snapshot,deepcopy,lambda state,s: snapshot(s,*state))
        assert control["quartets"] == 16
        for i,g in enumerate(groups):
            assert len(g["edits"]) == 513 and all(a!=b for a,b in zip(g["edits"],g["edits"][1:]))
            for mask in range(4):
                donor = groups[i^mask]
                assert oracle(g,c,donor,mask) == targets(donor,c)
            broken = oracle(g,c,g,0,ignore_release=True)
            assert broken[2][0] != targets(g,c)[2][0]
        for policy, results in data["results"].items():
            assert set(results) == set(CUTS) and set(results[c]) == set(EXCHANGES)
            assert results[c]["original"] == results[c]["sham"]
            panel = {}
            for name, mask in EXCHANGES.items():
                values = results[c][name]
                assert len(values) == 64
                rows = [dict(case=g,answers=a) for g,a in zip(groups,values)]
                panel[name] = counts(rows,c,mask)
            # Credit a causal quartet only on success before and after each exchange.
            panel["joint"] = sum(all(results[c][name][i] == targets(groups[i^mask],c)
                                     for i in range(j,j+4) for name,mask in EXCHANGES.items())
                                 for j in range(0,64,4))
            out[policy,c] = panel
    return out


def primitive(repo, groups):
    import importlib.util
    import torch as t
    import torch.nn.functional as F
    t.set_num_threads(1)
    source = repo / SOURCE
    assert subprocess.check_output(["git","-C",repo,"show",REV+":"+SOURCE]) == source.read_bytes()
    spec = importlib.util.spec_from_file_location("interleave", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    n = len(groups)

    def digits(key):
        return F.one_hot(t.tensor([g[key] if isinstance(key,str) else g["edits"][key]
                                   for g in groups])-1,7).float()

    def step(state, op, kappa):
        live, matrix, depth, top = state
        push, pop = int(op=="push"), int(op in ("rollback","release"))
        position = depth + push - pop
        prev = t.full((n,1,1),float(depth))
        k,v,b = module.naive_interleave(t.full_like(prev,float(position)),prev,
                                        live[:,None,None,:],t.full_like(prev,float(push)),
                                        t.full_like(prev,float(pop)),t.tensor([kappa]),8)
        # Standard unscaled delta update. Zero push/pop strengths give the identity.
        for j in range(2):
            q = k[:,j,0,:]
            error = v[:,j,0,:] - (q[:,:,None]*matrix).sum(1)
            matrix = matrix + b[:,j,0,None,None]*q[:,:,None]*error[:,None,:]
        read = (q[:,:,None]*matrix).sum(1)
        return (top if op=="rollback" else live, matrix, position, read)

    def run(cut,kappa):
        state = (t.cat([digits("outer"),digits("other_outer")],1),
                 t.zeros(n,8,14),0,t.zeros(n,14))
        state = step(state,"push",kappa)
        state = (t.cat([digits("inner"),digits("other_inner")],1),*state[1:])
        state = step(state,"push",kappa)
        state = (t.cat([digits("live"),digits(0)],1),*state[1:])
        if cut != "initial":
            for j in range(1,513):
                state = step((t.cat([state[0][:,:7],digits(j)],1),*state[1:]),"hold",kappa)
        if cut == "quoted":
            for _ in range(3):
                state = step(state,"hold",kappa)
        rel = step(state,"release",kappa)
        pushed = step(rel,"push",kappa)
        changed = step((t.cat([digits("new"),pushed[0][:,7:]],1),*pushed[1:]),"hold",kappa)
        reuse = step(changed,"rollback",kappa)
        forks = [state,step(state,"rollback",kappa),step(rel,"rollback",kappa),
                 reuse,step(reuse,"rollback",kappa)]
        reads = t.stack([s[0] for s in forks],1).view(n,5,2,7)
        assert t.isfinite(reads).all()
        expected = t.tensor([targets(g,cut) for g in groups])
        pred = reads.argmax(-1)+1
        exact = ((reads == reads.amax(-1,keepdim=True)).sum(-1)==1) & (pred==expected)
        return dict(histories=int(exact.all(2).all(1).sum()),
                    quartets=int(exact.view(-1,4,5,2).all(3).all(2).all(1).sum()),
                    max_error=float((reads-F.one_hot(expected-1,7)).abs().max()))
    return {str(k):{c:run(c,k) for c in CUTS} for k in (2.,32.)}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--evidence",type=Path,default=Path(__file__).parent/"evidence/four_histories.json")
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text())
    for key,panel in audit(data).items():
        print(*key,panel["original"],"joint quartets",panel["joint"])
    if args.upstream:
        print(json.dumps(primitive(args.upstream,data["cases"]),indent=2))

