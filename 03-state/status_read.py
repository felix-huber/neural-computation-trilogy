import argparse
import csv
import hashlib
import heapq
import html
import inspect
import json
import math
import platform
import pprint
import statistics
import urllib.parse
from pathlib import Path

import torch
import trainer

if not __debug__:
    raise RuntimeError("Run without -O")

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
torch.set_num_threads(1)
torch.manual_seed(101)
checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
model = trainer.RealBPE125MStateFormerLM(
    50257, checkpoint["arm"], d=256, nl=6, nh=8, w=64, ns=16, dm=64,
    train_topk=0, ram_ctx_value=True, ram_layer_idx=1, ram_stack_status_feedback=True)
model.load_state_dict(checkpoint["state_dict"], strict=True)
model.eval()
tokenizer = trainer.load_bpe_tokenizer()
panel = []
for module in (csv, heapq, html, pprint, statistics, urllib.parse):
    tokens = tokenizer.encode(inspect.getsource(module), add_special_tokens=False)
    assert len(tokens) >= 641
    panel.append(torch.tensor([tokens[i:i+129] for i in range(0, 640, 128)]))
batch = torch.cat(panel)
projection = model.ram.depth_proj
captured = []


@torch.inference_mode()
def run(path):
    def intercept(layer, inputs, output):
        flags, = inputs
        assert flags.shape == (5, 128, 2)
        captured.append(flags.clone())
        if path in ("zero", "both_zero"):
            return torch.zeros_like(output)
        if path == "previous":
            return torch.nn.functional.linear(torch.cat([flags[:1], flags[:-1]]), layer.weight)
        return output

    handle = projection.register_forward_hook(intercept)
    silence = None
    if path in ("read_zero", "both_zero"):
        silence = model.ram.out_norm.register_forward_hook(
            lambda layer, inputs, output: torch.zeros_like(output))
    results, banks = [], []
    try:
        for examples in panel:
            x, y = examples[:, :-1], examples[:, 1:]
            logits, bank, _ = model(x, temp=0.1)
            assert torch.isfinite(logits).all()
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="none").reshape(5, 128)
            results.append(loss[1:].double().sum(dim=1))
            banks.append({k: v.clone() for k, v in bank.items() if isinstance(v, torch.Tensor)})
            assert {"K", "V", "occ", "S0_valid", "S1_valid"} <= banks[-1].keys()
    finally:
        handle.remove()
        if silence is not None:
            silence.remove()
    assert len(captured) == 6
    status = torch.stack(captured)
    captured.clear()
    return torch.stack(results), banks, status


normal, banks, flags = run("normal")
losses = {"normal": normal}
for method in ("zero", "previous", "read_zero", "both_zero"):
    loss, edited, status = run(method)
    assert torch.equal(status, flags)
    for left, right in zip(banks, edited):
        assert left.keys() == right.keys()
        assert all(torch.equal(left[k], right[k]) for k in left)
    losses[method] = loss
assert int((flags[:, 1:] != flags[:, :-1]).any(-1).sum()) > 0
report = dict(
    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    config_hash=checkpoint["config_hash"], python=platform.python_version(), torch=torch.__version__,
    tokenizer=tokenizer.name, token_array_sha256=hashlib.sha256(batch.numpy().tobytes()).hexdigest(),
    modules=["csv", "heapq", "html", "pprint", "statistics", "urllib.parse"],
    targets_per_block=128, blocks_per_module=4, total_targets=3072,
    returned_tensors_equal=sorted(banks[0]), status_equal=True,
    status_substitution_changed_positions=int((flags[:, 1:] != flags[:, :-1]).any(-1).sum()),
    binary_flags=bool(((flags == 0) | (flags == 1)).all()),
    block_nll_sums={k: v.tolist() for k,v in losses.items()},
    ppl={k: math.exp(v.sum().item()/3072) for k,v in losses.items()},
    normal_lower_blocks={k: int((normal < v).sum()) for k,v in losses.items() if k != "normal"})
print({k:v for k,v in report.items() if k != "block_nll_sums"})
with args.out.open("x") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
