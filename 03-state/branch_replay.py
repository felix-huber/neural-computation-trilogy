"""CPU replay of the four continuations and controller-history intervention.
Usage: python branch_replay.py base.pt controller.pt corpus.pt output.json
See README for the two source revisions. Use trusted local inputs only.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

base, adapter, cache, out = map(Path, sys.argv[1:])
assert not out.exists()
torch.set_num_threads(2)
torch.manual_seed(101)
for name in list(os.environ):
    if name.startswith("STUDIO_HASH_RAM_"):
        del os.environ[name]
for k, v in dict(TRUNK="swa", WRITE_LAGS="1,2,2", DELTA_HASH=1, BUCKETS=16,
                 DTAG=32, DM=32, FREEZE_PAYLOAD=1, DECOUPLE_CACHE=1, TWO_WAY_KTAG=0,
                 NAME_AGNOSTIC=1, LOCAL_SP=1, ALPHA_EQUIV=1, ZERO_HOLD_SP=1,
                 TIED_TX_GATES=1, COSINE_SP=1, GATE_MODE="entmax15").items():
    os.environ["STUDIO_HASH_RAM_" + k] = str(v)
# Import the specified trainer before the experimental module changes sys.path.
import run_stateformer_125m_6arm_h100 as sf
from spin_gemma4 import eval_impossible_history as ev

ev.hram._install_hash_ram_patch()
tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
d, nl, nh, dm, _ = sf.size_preset("15m")
m = sf.RealBPE125MStateFormerLM(tok.vocab_size, "DeltaNet-Savepoint-HeadSub",
                               d=d, nl=nl, nh=nh, w=64, dm=dm, ram_layer_idx=3)
ck = torch.load(base, map_location="cpu", weights_only=False)
m.load_state_dict(ck.get("state_dict", ck.get("model_state_dict", ck.get("model", ck))), strict=True)
m.eval()
native = m.ram._compute_spp
w = torch.load(adapter, map_location="cpu", weights_only=True)["sp_w"]
assert list(w.shape) == [3, 4*d]
w = w / w.norm(dim=-1, keepdim=True).clamp_min(1.)
r = w.norm(dim=-1)
wt = torch.load(cache, map_location="cpu", weights_only=False)["st_prose_toks"]
if isinstance(wt, list) and wt and isinstance(wt[0], list):
    wt = [t for row in wt for t in row]
_, names = sf.select_disjoint_single_token_words(tok, 16)
digits = {tok.encode(" " + str(i))[0]: i for i in range(1,8)}


def adapted(hn, en_x, xe_hist, eq_feats):
    pad = en_x.new_zeros(en_x.size(0),4,d) if xe_hist is None else xe_hist
    full = torch.cat((pad, en_x), dim=1)
    window = torch.cat([full[:,j:j+en_x.size(1)] for j in (4,3,2,1)], dim=-1)
    z = 22 * (F.normalize(window.float(), dim=-1) @ w.T - .42*r) - .6*(1-r)
    return F.softmax(F.pad(z,(1,0)), dim=-1)


def run(tokens, state, policy, actions, history=None):
    """Specify only stack actions. The network still writes, addresses and reads."""
    def stack(hn, en_x, xe_hist=None, eq_feats=None):
        fn = adapted if policy == "adapted" else native
        p = fn(hn,en_x,xe_hist if history is None else history,eq_feats).clone()
        if policy in ("silence","both"):
            p.zero_()
            p[...,0] = 1
        for pos,act in actions.items():
            if policy == "silence":
                p[:,pos] = native(hn,en_x,xe_hist,eq_feats)[:,pos]
            elif policy in ("commands","both"):
                p[:,pos] = 0
                p[:,pos,act] = 1
        return p
    m.ram._compute_spp = stack
    s = ev._clone_rec_state(state) if state is not None else None
    logits, _, info = m(torch.as_tensor(tokens),rec_state=s,use_cache=True)
    # Pass all vocabulary entries to argmax. Every non-answer stays in the record.
    tids = logits[:,-1].argmax(-1).tolist()
    return [digits.get(tid, "token_"+str(tid)) for tid in tids],info["rec_state"]


def trials(corpus):
    group = [ev.build_impossible_history_pair(tok,corpus,names,i,flen_seg=80) for i in range(16)]
    t = group[0]
    assert all(g["sp_push_positions"] == t["sp_push_positions"] for g in group)
    def batch(k):
        return torch.tensor([g[k] for g in group])
    f,q,L,R = (batch(k) for k in ("fl_post","q_a","rel_line","rb_line"))
    assert f.size(1) == 82
    rec = {}
    def join(*args):
        return torch.cat(args,dim=1)
    def futures(state):
        answers = []
        for a,b in [(L,L),(R,L),(L,R),(R,R)]:
            acts = {a.size(1)-2:3 if a is L else 2, join(a,f,b).size(1)-2:3 if b is L else 2}
            answers.append(run(join(a,f,b,f,q),state,policy,acts)[0])
        return answers
    for policy in ("native","silence","commands","both","adapted"):
        pushes = dict.fromkeys(t["sp_push_positions"],1)
        a,b = [run(batch(key),None,policy,pushes)[1] for key in ("hist_a","hist_b")]
        c = ev.transplant_inner_saved_frame(a,b)
        rec[policy] = futures(c)
        if policy in ("both","adapted","native"):
            rec[policy+"_source"] = futures(a)
            rec[policy+"_donor"] = futures(b)
            for target in ("inner","outer"):
                rec[policy+"_no_"+target] = futures(ev.zero_saved_frame(c,target=target))
    # Adapter only. Freeze after a shared suffix, then ask either question.
    neutral = torch.tensor([tok.encode("ordinary\n")]*16)
    assert L.size(1) == neutral.size(1) == 2
    rec["delays"] = {}
    for gap in (0,4,82,400):
        suffix = f.repeat(1,5)[:,:gap]
        states = [run(join(line,suffix),c,"adapted",{})[1] for line in (L,neutral)]
        histories = [s["ram"]["_xe_hist"] for s in states]
        if gap >= 4:
            assert torch.equal(*histories)
        rows = []
        for j,s in enumerate(states):
            live = run(join(f,q),s,"adapted",{})[0]
            default = run(join(R,f,q),s,"adapted",{})[0]
            crossed = [run(join(R,f,q),s,"adapted",{},h)[0] for h in histories]
            assert default == crossed[j]
            rows.append([live,*crossed])
        rec["delays"][str(gap)] = rows
    for i,g in enumerate(group):
        row = dict(index=i,live=g["v_live"],inner=g["v_inner_b"],outer=g["v_outer_a"],
                   source_inner=g["v_inner_a"],donor_outer=g["v_outer_b"],line_lengths=[2,2])
        for key, cells in rec.items():
            if key != "delays":
                row[key] = [cell[i] for cell in cells]
        row["delays"] = {gap:[[v[i] for v in state] for state in pair]
                         for gap,pair in rec["delays"].items()}
        yield row


def prose():
    from datasets import load_dataset
    rows = load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="test")
    buf, n = [], 0
    for row in rows:
        t = row["text"]
        if t.strip():
            buf.append(t)
            n += len(t)
            if n >= 600000:
                break
    ids = tok.encode("\n".join(buf),add_special_tokens=False)
    assert sf._token_ids_sha256(ids) == "3fd5668b0c0694d0f87dc186888b8843d042226767a8687c63e43bd3115c8eb2"
    return ids


if __name__ == "__main__":
    with torch.inference_mode():
        m.head.register_forward_pre_hook(lambda module,args: (args[0][:,-1:],))
        text = prose()
        data = dict(torch_version=str(torch.__version__),parameters=sum(p.numel() for p in m.parameters()),
                    layers=nl,controller_parameters=w.numel(),vocabulary=len(tok),
                    inputs=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (base,adapter,cache)],
                    test_ids=sf._token_ids_sha256(text),counter_length=len(wt),counter_zeros=wt.count(0))
        for key,corpus in (("text",text),("counter",wt)):
            data[key+"_blocks"] = len({tuple(ev.build_impossible_history_pair(tok,corpus,names,i)["fl_post"]) for i in range(16)})
            print(key,data[key+"_blocks"],flush=True)
            data[key] = list(trials(corpus))
            print([r["both"] for r in data[key]],flush=True)
        with out.open("x") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
