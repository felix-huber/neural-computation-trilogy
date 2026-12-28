"""Decode ten observations from a synthetic 4-8-1 learner. No teacher dependency."""

import numpy as np
from pathlib import Path

eta = 1 / 16
mu = 0.6
obs = [0, 1, 2, 3, 32]


def join(w, b, v, c):
    return np.concatenate([w.reshape(-1, 32), b, v, c.reshape(-1, 1)], 1)


def split(p):
    return p[:, :32].reshape(-1, 8, 4), p[:, 32:40], p[:, 40:48], p[:, 48]


def update(a, m, s):
    w, b, v, c = split(a)
    h = np.tanh(w @ s[:4] + b)
    err = (h * v).sum(1) + c - s[4]
    db = err[:, None] * v * (1 - h * h)
    grad = join(db[:, :, None] * s[:4], db, err[:, None] * h, err)
    vel = mu * m + grad
    return a - eta * vel, vel


def invert(a, m, y):
    dw = y - a[0, obs[:5]] + eta * mu * m[0, obs[:5]]
    if abs(dw[4]) < 1e-14:
        raise ValueError("uninformative bias displacement")
    x = dw[:4] / dw[4]
    w, b, v, c = split(a)
    h = np.tanh(w[0] @ x + b[0])
    q = eta * v[0, 0] * (1 - h[0] * h[0])
    assert abs(q) > 1e-14
    return np.r_[x, h @ v[0] + c[0] + dw[4] / q]


def replay_path(p, replies):
    a = p.copy()
    m = np.zeros_like(a)
    data = []
    for y in replies:
        raw = invert(a, m, y)
        data.append(raw)
        a, m = update(a, m, raw)
    return np.array(data)


def inputs():
    root = Path(__file__).parent
    a = np.load(root / "starts.npy", allow_pickle=False)
    r = np.load(root / "records.npy", allow_pickle=False)
    assert a.shape == (100, 49) and r.shape == (100, 10, 5)
    assert r.nbytes == 100 * 400
    return a, r


if __name__ == "__main__":
    assert __debug__
    a, r = inputs()
    recovered = np.stack(
        [replay_path(p[None, :], v) for p, v in zip(a, r, strict=True)]
    )
    assert np.isfinite(recovered).all()
    print(
        "Examples reconstructed per panel:",
        recovered.shape[1],
        "panels:",
        len(recovered),
    )
    print("First recovered example:", recovered[0, 0])
