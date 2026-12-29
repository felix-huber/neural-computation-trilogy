"""Two retrospective checks on fixed weights and the identity start."""
import json
from itertools import permutations
from statistics import median

import numpy as np
import torch
from serial import root


def alternating(m, v, w, bias, table):
    pairs = list(permutations(range(len(m)), 2))
    letters = np.array(pairs).T
    mat, state, readout, offset = [torch.as_tensor(x, dtype=torch.float32) for x in (m, v, w, bias)]
    state = state.expand(len(pairs), -1)
    target = np.zeros(len(pairs), dtype=int)
    for t in range(16384):
        indices = letters[t % 2]
        state = torch.bmm(mat[indices], state.unsqueeze(-1)).squeeze(-1)
        scores = state @ readout.T + offset
        assert torch.isfinite(scores).all()
        target = table[indices, target]
        if (scores.argmax(-1).numpy() != target).any():
            return t + 1
    raise ValueError("censored minimum")


def displacement(mat, v, action):
    state = 0
    for order in range(1, len(action) + 1):
        state = action[state]
        if state == 0:
            return np.linalg.norm(np.linalg.matrix_power(mat.astype(np.float64), order) @ v - v)
    raise ValueError("no return to identity")


for panel, archive, n in [("serial", "expanded", 42), ("transfer", "transfer", 17)]:
    rows = [json.loads(line) for line in (root / f"{panel}.jsonl").read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == n
    longer = 0
    ratios, reversals, margins, changed, concordant = [], [], [], 0, 0
    with np.load(root / f"{archive}.npz", allow_pickle=False) as data:
        for r in rows:
            name = r["id"]
            m, g, v, w, b, table = [data[f"{name}_{k}"] for k in ("m", "g", "v", "w", "bias", "table")]
            times = [alternating(mat, v, w, b, table) for mat in (m, g)]
            ratios.append(times[1] / times[0])
            if r["g"][0] > r["m"][0] and times[1] < times[0]:
                reversals.append(name)
            signs = []
            for i, action in enumerate(table):
                delta = displacement(g[i], v, action) - displacement(m[i], v, action)
                shift = r["g"][1][i] - r["m"][1][i]
                if shift and delta:
                    longer += int(shift > 0)
                    signs.append(bool(delta * shift < 0))
            changed += len(signs)
            concordant += sum(signs)
            if signs:
                margins.append(sum(signs) / len(signs))
    print(panel, "alternating", len(reversals), "reversals", "median ratio", round(median(ratios), 5), "loss10 among gains", sum(x <= .9 and r["g"][0] > r["m"][0] for x, r in zip(ratios, rows)))
    print(panel, "displacement direction", concordant, "/", changed, "checkpoint median", median(margins), "n", len(margins), "longer", longer, "shorter", changed - longer)
