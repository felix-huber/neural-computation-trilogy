"""Use the same arguments as branch_replay.py with an unused output path."""
import json
import os
import torch
from torch.nn import functional as F
import branch_replay as b

m = b.m.requires_grad_(False)
qs = [0., .5, 1.]
corpus = b.prose() if os.environ.get("FILLER") == "text" else b.wt


def measure(i):
    t = b.ev.build_impossible_history_pair(b.tok,corpus,b.names,i,flen_seg=80)
    past, gap, query = t["hist_a"],t["fl_post"],t["q_a"]
    release, rollback = t["rel_line"],t["rb_line"]
    save1, save2 = t["sp_push_positions"]
    pos = len(past)+len(release)-2
    end = len(past+release+gap+rollback)-2
    x = past+release+gap+rollback+gap+query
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
    logits, _, _ = m(torch.tensor([x]*len(qs)))
    # Command timing is fixed. The following next tokens, including separators,
    # are teacher-forced. The final target is the original outer value.
    l = logits[:,pos:,:]
    y = torch.tensor([x[pos+1:]+gold]*len(qs))
    ce = F.cross_entropy(l.transpose(1,2),y,reduction="none")
    answer, = torch.autograd.grad(ce[:,-1].sum(),u,retain_graph=True)
    total, = torch.autograd.grad(ce.sum(),u)
    assert torch.isfinite(total).all() and torch.isfinite(answer).all()
    return dict(index=i,outer=t["v_outer_a"],inner=t["v_inner_a"],live=t["v_live"],
                answer=answer.tolist(),summed=total.tolist(),tokens=len(x),
                answer_loss=ce[:,-1].detach().tolist())


data = dict(q=qs,u=.5,rows=[])
for i in range(16):
    row = measure(i)
    print(i,row["answer"],row["summed"],flush=True)
    data["rows"].append(row)
with b.out.open("x") as f:
    json.dump(data,f,indent=2)
    f.write("\n")
