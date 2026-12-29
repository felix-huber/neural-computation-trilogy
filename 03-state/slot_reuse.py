"""Replay three continuation tests on a trusted local CPU checkpoint."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch as t
from transformers import AutoTokenizer
import run_stateformer_125m_6arm_h100 as sf
from spin_gemma4 import eval_impossible_history as ih
from spin_gemma4 import hash_savepoint_ram as hr

parser = argparse.ArgumentParser()
for name in ("base", "cache", "out"):
    parser.add_argument(name, type=Path)
parser.add_argument("--adapter", type=Path)
parser.add_argument("--text", action="store_true")
args = parser.parse_args()
assert not args.out.exists() and sf is hr.sf
t.set_num_threads(2)
t.set_grad_enabled(False)
t.manual_seed(101)
tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
_, words = sf.select_disjoint_single_token_words(tok, 16)
counts = t.load(args.cache, map_location="cpu", weights_only=False)["st_prose_toks"]
if isinstance(counts[0], list):
    counts = [a for row in counts for a in row]
for key in list(os.environ):
    if key.startswith("STUDIO_HASH_RAM_"):
        del os.environ[key]
scratch = int(args.adapter is None)
for key, value in dict(TRUNK="swa", WRITE_LAGS="1,2,2", DELTA_HASH=1, BUCKETS=16,
        DTAG=32, DM=32, FREEZE_PAYLOAD=1, DECOUPLE_CACHE=1, TWO_WAY_KTAG=0,
        NAME_AGNOSTIC=1, LOCAL_SP=1, ALPHA_EQUIV=1, ZERO_HOLD_SP=1,
        TIED_TX_GATES=1, COSINE_SP=1, GATE_MODE="entmax15", CACHE_LAG2=scratch,
        RESIDUAL_TX=scratch, SMOOTH_CONE_SP=scratch).items():
    os.environ["STUDIO_HASH_RAM_"+key] = str(value)
hr._install_hash_ram_patch()
d, nl, nh, dm, _ = sf.size_preset("15m")
m = sf.RealBPE125MStateFormerLM(tok.vocab_size, "DeltaNet-Savepoint-HeadSub",
                            d=d, nl=nl, nh=nh, w=64, dm=dm, ram_layer_idx=3)
ck = t.load(args.base, map_location="cpu", weights_only=False)
m.load_state_dict(ck.get("state_dict", ck.get("model_state_dict", ck.get("model", ck))))
if args.adapter:
    m.ram.iso_sp = True
    m.ram.sp_eq_lags = 0
    m.ram.sp_scale = 26.
    m.ram.sp_cone_margin = .50
    m.ram.sp = t.nn.Linear(192, 3, bias=False)
    m.ram.sp.weight.data.copy_(t.load(args.adapter, map_location="cpu", weights_only=True)["sp_weight"])
    m.ram.sp_margin = m.ram.sp_eq = None
m.eval()
m.head.register_forward_pre_hook(lambda module, inputs: (inputs[0][:, -1:],))


def encode(s):
    return tok.encode(s, add_special_tokens=False)


def step(rows, state=None, force=None):
    original = m.ram._compute_spp

    def intervene(*a, **kw):
        p = original(*a, **kw)
        p[:, 0] = 0
        p[:, 0, force] = 1
        return p

    if force is not None:
        m.ram._compute_spp = intervene
    try:
        frozen = ih._clone_rec_state(state) if state is not None else None
        logits, _, trace = m(t.tensor(rows), use_cache=True, rec_state=frozen)
        assert t.isfinite(logits).all()
        return logits[:, -1].argmax(-1).tolist(), trace["rec_state"]
    finally:
        if force is not None:
            m.ram._compute_spp = original


def sizes(state):
    storages = {}
    logical = 0

    def visit(x):
        nonlocal logical
        if isinstance(x, t.Tensor):
            store = x.untyped_storage()
            storages[store.data_ptr()] = store.nbytes()
            logical += x.numel()*x.element_size()
        elif isinstance(x, (tuple, list, dict)):
            for child in (x.values() if isinstance(x, dict) else x):
                visit(child)
        else:
            assert x is None or isinstance(x, (int, float, str))
    visit(state)
    return dict(logical=logical, backing=sum(storages.values()))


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


if args.text:
    counts = prose()

cases = [ih.build_impossible_history_pair(tok, counts, words, i, flen_seg=80) for i in range(16)]
rows = []
for r in cases:
    values = [r["v_"+k] for k in ("live","inner_a","outer_a","inner_b","outer_b")]
    rows.append(values[:3] + [min(set(range(1,8))-set(values))])
targets = [[encode(" "+str(i))[0] for i in row] for row in rows]
question = [r["q_a"] for r in cases]
pop = [r["rb_line"] + r["fl_post"] for r in cases]
edit = [encode(f"savepoint\nset {r['a']} = {row[3]}\n") for r,row in zip(cases,rows)]
out = dict(filler=sf._token_ids_sha256(counts) if args.text else "counts",
           inputs=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.base,args.cache,args.adapter) if p],
           counts=len(counts), zeros=sum(int(c==0) for c in counts), targets=targets, panels={})


def test(name, state, sequence):
    answers = []
    for j in range(len(sequence)):
        if j:
            state = step(pop, state)[1]
        answers.append(step(question, state)[0])
    scores = [[a[i] == target[k] for a,k in zip(answers,sequence)] for i,target in enumerate(targets)]
    print(name, list(map(sum, zip(*scores))), sum(map(all,scores)), flush=True)
    return dict(answers=answers, sequence=sequence)


def build(depth):
    rows = []
    for r in cases:
        row = r["hist_a"].copy()
        for pos in r["sp_push_positions"][depth:]:
            assert row[pos-1:pos+2] == encode("savepoint\n")
            row[pos-1:pos+2] = encode("ordinary.\n")
        rows.append(row)
    return step(rows)[1]


def delayed(state, gap, command="ordinary", force=None):
    suffix = [encode(command+"\n") + [198] +
              sf.nested_filler(counts, random.Random(9000+i*131+gap), gap, 198) + [198]
              for i in range(16)]
    return step(suffix, state, force)[1]


def record(key, state, seq):
    size = sizes(state)
    print(size, flush=True)
    out["panels"][key] = dict(**size, **test(key, state, seq))


two = build(2)
for gap in (4,80,400):
    record("gap"+str(gap), delayed(two,gap), [0,1,2])
one = delayed(build(1),400)
record("one",one,[0,2])
record("zero",delayed(build(0),400),[0])
for name, control in (("direct",None), ("release",None), ("forced",3), ("hold",0)):
    prefix = one if name == "direct" else delayed(two,400,"release",control)
    record(name,step(edit,prefix)[1],[3,0,2])
with args.out.open("x") as f:
    json.dump(out,f,indent=2)
    f.write("\n")
