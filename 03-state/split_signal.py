"""Use the same arguments as branch_replay.py with an unused output path."""
import json
import os
import torch
from torch.nn import functional as F
import branch_replay as b

m = b.m.requires_grad_(False)
qs = [1., 1.]
text = b.prose()
rotate = os.environ.get("ROTATE") == "1"


def measure(i):
    t = b.ev.build_impossible_history_pair(b.tok,b.wt,b.names,i,flen_seg=80)
    past, gap, query = t["hist_a"],t["fl_post"],t["q_a"]
    release, rollback = t["rel_line"],t["rb_line"]
    save1, save2 = t["sp_push_positions"]
    pos = len(past)+len(release)-2
    end = len(past+release+gap+rollback)-2
    other = b.ev.build_impossible_history_pair(b.tok,text,b.names,i,flen_seg=80)
    assert gap != other["fl_post"] and len(gap)==len(other["fl_post"])
    inputs = [g["hist_a"]+release+g["fl_post"]+rollback+g["fl_post"]+query for g in (t,other)]
    if rotate:
        next_block = b.ev.build_impossible_history_pair(b.tok,text,b.names,(i+1)%16,flen_seg=80)["fl_post"]
        assert next_block != other["fl_post"]
        inputs = [inputs[1],other["hist_a"]+release+other["fl_post"]+rollback+next_block+query]
    x = inputs[0]
    gold = b.tok.encode(" "+str(t["v_outer_a"]))
    assert len(gold)==1
    u = torch.full((len(qs),),.5,requires_grad=True)

    def mixed(hn, en_x, *unused):
        assert en_x.shape[:2] == (len(qs),len(x))
        p = en_x.new_zeros(len(qs),len(x),4)
        p[:,save1,1] = 1.
        p[:,save2,1] = torch.tensor(qs)
        p[:,pos,3] = u
        p[:,end,2] = 1.
        p[:,:,0] = 1.-p[:,:,1:].sum(-1)
        return p

    m.ram._compute_spp = mixed
    logits, _, _ = m(torch.tensor(inputs))
    # Command timing is fixed. The following next tokens, including separators,
    # are teacher-forced. The final target is the original outer value.
    l = logits[:,pos:,:]
    y = torch.tensor([seq[pos+1:]+gold for seq in inputs])
    ce = F.cross_entropy(l.transpose(1,2),y,reduction="none")
    # Partition by the next token being predicted, including the final answer.
    ends = [0, end-pos+1, end-pos+1+len(gap), len(x)-pos-1, len(x)-pos]
    split = {}
    for key,lo,hi in zip(["through_rollback","second_filler","query","answer"],ends,ends[1:]):
        derivative, = torch.autograd.grad(ce[:,lo:hi].sum(),u,retain_graph=True)
        split[key] = derivative.tolist()
    rec = dict(index=i,split=split)
    if i == 0:
        estimates = []
        with torch.no_grad():
            for value in (.49,.51):
                u.fill_(value)
                logits, _, _ = m(torch.tensor(inputs))
                estimates.append(F.cross_entropy(logits[:,pos:,:].transpose(1,2),y,reduction="none").double())
        fd = (estimates[1]-estimates[0])/.02
        rec.update(fd_total=fd.sum(1).tolist(),fd_answer=fd[:,-1].tolist())
    return rec


data = dict(conditions=["text","rotated"] if rotate else ["counter","text"],rows=[])
for i in range(16):
    row = measure(i)
    print(row,flush=True)
    data["rows"].append(row)
with b.out.open("x") as f:
    json.dump(data,f,indent=2)
    f.write("\n")
