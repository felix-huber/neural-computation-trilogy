"""Cross the direction and length of matching states only at readout."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from serial import root


def cross(weights, start, w, bias, table, seed, repeat):
    n = len(table) if repeat else 128
    cap = 16384 if repeat else 65536
    rng = np.random.default_rng(seed)
    truth = np.zeros(n, dtype=int)
    hidden = [start.expand(n, -1) for _ in weights]
    horizons = np.full(4, cap+1)
    for t in range(0, cap, 512):
        seq = np.broadcast_to(np.arange(n)[:,None], (n,512)) if repeat else rng.integers(0,len(table),size=(n,512))
        target = np.empty_like(seq)
        history = [[], []]
        for j, a in enumerate(seq.T):
            truth = table[a, truth]
            target[:,j] = truth
            for i, mat in enumerate(weights):
                hidden[i] = torch.bmm(mat if repeat else mat[a], hidden[i].unsqueeze(-1)).squeeze(-1)
                history[i].append(hidden[i])
        x, y = [torch.stack(h, 1) for h in history]
        ratio = y.norm(dim=-1, keepdim=True) / x.norm(dim=-1, keepdim=True)
        for i, z in enumerate((x, y, x * ratio, y / ratio)):
            if horizons[i] <= cap:
                continue
            scores = z @ w.T + bias
            assert torch.isfinite(scores).all()
            wrong = scores.argmax(-1).numpy() != target
            hit = np.flatnonzero(wrong.any(axis=0) if repeat else wrong.mean(axis=0) > .05)
            if hit.size:
                horizons[i] = t + 1 + hit[0]
        if (horizons <= cap).all():
            break
    return horizons.tolist()


def evaluate(job):
    panel, r = job
    archive, seed = {"serial": ("expanded", 99991225), "transfer": ("transfer", 2026122599)}[panel]
    name = r["id"]
    with np.load(root / f"{archive}.npz", allow_pickle=False) as data:
        m, g, start, w, bias = [torch.tensor(data[f"{name}_{a}"], dtype=torch.float32) for a in ("m", "g", "v", "w", "bias")]
        table = data[f"{name}_table"]
    random, repeat = [cross((m, g), start, w, bias, table, seed, mode) for mode in (False, True)]
    for i, key in enumerate(("m","g")):
        assert random[i] == r[key][0] and repeat[i] == min(r[key][1]), name
    return dict(panel=panel, name=name, random=random, repeat=repeat)


if __name__ == "__main__":
    jobs = []
    for panel in ("serial","transfer"):
        for line in (root / f"{panel}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["g"][0] > r["m"][0] and min(r["g"][1]) < min(r["m"][1]):
                jobs.append((panel, r))
    assert len(jobs) == 18
    with ProcessPoolExecutor(max_workers=3) as pool:
        for record in pool.map(evaluate, jobs):
            print(json.dumps(record), flush=True)
