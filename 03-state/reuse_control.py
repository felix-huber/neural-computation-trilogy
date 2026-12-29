"""Isolate release and the subsequent save on the unedited two-key panel."""
import json
from pathlib import Path
import torch
import branch_replay as br
from four_histories import cases

data = json.loads((Path(__file__).parent/"evidence/four_histories.json").read_text())
assert __debug__ and data["cases"] == list(cases(br.names))
assert data["inputs"] == [br.hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (br.base,br.adapter,br.cache)]
br.m.head.register_forward_pre_hook(lambda module,args: (args[0][:,-1:],))
adapt = br.adapted


def segment(s, lines, forced=None):
    rows = [br.tok.encode(l,add_special_tokens=False) for l in lines]
    assert len(rows)==len(batch) and len(set(map(len,rows)))==1

    def controlled(*args):
        p = adapt(*args)
        if forced:
            p[:, -2] = 0
            p[:, -2,forced] = 1
        return p

    br.adapted = controlled
    return br.run(torch.tensor(rows),s,"adapted",{})


def read(s):
    return [list(pair) for pair in zip(*(segment(s,[f"# {g[k]} =" for g in batch])[0]
                                          for k in ("x","y")))]


@torch.inference_mode()
def run():
    record = {policy:[] for policy in ("adapted","release","save","both")}
    for start in range(0,64,16):
        global batch
        batch = data["cases"][start:start+16]
        prefix = []
        for g in batch:
            x,y = g["x"],g["y"]
            lines = "".join(f"set {x} = {g[k]}\nset {y} = {g['other_'+k]}\nsavepoint\n"
                            for k in ("outer","inner"))
            prefix.append(lines+f"set {x} = {g['live']}\nset {y} = {g['edits'][0]}\n")
        _,cut = segment(None,prefix)
        for policy in record:
            _,rel = segment(cut,["release\n"]*16,3 if policy in ("release","both") else None)
            _,save = segment(rel,["savepoint\n"]*16,1 if policy in ("save","both") else None)
            _,new = segment(save,[f"set {g['x']} = {g['new']}\n" for g in batch])
            _,one = segment(new,["rollback\n"]*16)
            _,two = segment(one,["rollback\n"]*16)
            record[policy].extend(list(row) for row in zip(read(new),read(one),read(two)))
    for policy, rows in record.items():
        expected = [[[g["new"],g["edits"][0]],[g["live"],g["edits"][0]],
                     [g["outer"],g["other_outer"]]] for g in data["cases"]]
        print(policy,[sum(r[j]==e[j] for r,e in zip(rows,expected)) for j in range(3)],
              sum(r==e for r,e in zip(rows,expected)))
    original = data["results"]["adapted"]["initial"]["original"]
    assert [r[1:] for r in record["adapted"]] == [r[3:] for r in original]
    with br.out.open("x") as f:
        json.dump(record,f)


if __name__ == "__main__":
    run()
