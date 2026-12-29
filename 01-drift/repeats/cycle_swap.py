"""Cross complete cycles and suffixes at each tested prefix, including a half-length control."""
from serial import root
import json
import numpy as np


def order(action):
    h = 0
    for m in range(1, len(action) + 1):
        h = action[h]
        if h == 0:
            return m
    raise ValueError("no return")


def halves(a, b, hist, t):
    k = t // 2
    return np.array([np.linalg.matrix_power(a, t-k) @ hist[1, k],
                     np.linalg.matrix_power(b, k) @ hist[0, t-k]])


# With an identity baseline and a doubling edit the exponent counts edited steps.
unit = np.eye(1)
test = np.array([[[1.]] * 8, [[float(2**i)] for i in range(8)]])
for length in range(1, 8):
    assert (halves(unit, 2 * unit, test, length) == 2**(length//2)).all()


def shortest(weights, v, w, bias, table, cap):
    first = np.full(6, cap + 1)
    for i, action in enumerate(table):
        m = order(action)
        a, b = [x[i].astype(np.float64) for x in weights]
        hist = np.empty((2, cap + 1, len(v)))
        hist[:, 0] = v
        for t in range(1, cap + 1):
            hist[0, t] = a @ hist[0, t - 1]
            hist[1, t] = b @ hist[1, t - 1]
        z = np.array([v, v], dtype=np.float64)
        state = 0
        for t in range(1, cap + 1):
            state = action[state]
            if t % m == 0:
                z = hist[::-1, t].copy()
            else:
                z = np.array([a @ z[0], b @ z[1]])
            half = halves(a, b, hist, t)
            scores = np.vstack((hist[:, t], z, half)) @ w.T + bias
            assert np.isfinite(scores).all()
            first[(scores.argmax(1) != state) & (first > t)] = t
    return first.tolist()


for panel, archive in (("serial","expanded"),("transfer","transfer")):
    with np.load(root / f"{archive}.npz", allow_pickle=False) as data:
        for line in (root / f"{panel}.jsonl").read_text().splitlines():
            r = json.loads(line)
            name = r["id"]
            earlier, later = min(r["g"][1]), min(r["m"][1])
            if r["g"][0] <= r["m"][0] or earlier >= later:
                continue
            m, g, v, w, bias, table = [data[f"{name}_{a}"] for a in ("m","g","v","w","bias","table")]
            times = shortest([m, g], v, w, bias, table, 2 * later)
            assert times[0] <= 2 * later and times[1] <= 2 * later
            orders = [order(table[i]) for i,t in enumerate(r["g"][1]) if t == earlier]
            print(json.dumps({"id": name, "fp32": [later, earlier], "fp64": times, "cap": 2 * later, "orders": orders}), flush=True)
