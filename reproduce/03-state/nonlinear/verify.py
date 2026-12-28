"""Regenerate the synthetic teacher with autograd. Compare states, velocities and predictions."""

import numpy as np
import torch as t
from successor import inputs, eta, mu, join, split, update, replay_path

assert __debug__
t.set_num_threads(1)
t.set_default_dtype(t.float64)
masks = np.array([[bool(i >> k & 1) for k in range(10)] for i in range(1024)])
test = np.flatnonzero(masks.sum(1) >= 2)
obs = [0, 1, 2, 3, 32, 48]
prefix = [2**j - 1 for j in range(1, 11)]
single = [2**j for j in range(10)]
evaluation = [i for i, n in enumerate(test) if n not in set(prefix + [513])]


def draw(seed, discrete):
    rng = np.random.default_rng(seed)
    W = rng.uniform(-0.25, 0.25, (1, 8, 4))
    W[:, :, 3] = 0
    v = rng.uniform(0.125, 0.25, (1, 8)) * rng.choice([-1, 1], (1, 8))
    p = join(W, np.zeros_like(v), v, np.zeros(1))
    records = (
        rng.integers(-8, 9, (10, 5)) / 8 if discrete else rng.uniform(-1, 1, (10, 5))
    )
    records[-1] = [0, 0, 0, rng.choice([-1.0, 1.0]), 0]
    return p, records, rng.uniform(-1, 1, (3, 5)), rng.uniform(-1, 1, (16, 4))


def teacher_step(p, m, r):
    a = p.detach().requires_grad_()
    X = t.as_tensor(r)
    h = t.tanh(
        (a[:, :32].view(-1, 8, 4) * X[..., :4].unsqueeze(-2)).sum(-1) + a[:, 32:40]
    )
    pred = (h * a[:, 40:48]).sum(1) + a[:, 48]
    grad = t.autograd.grad(0.5 * (pred - X[..., 4]).square().sum(), a)[0]
    u = mu * m + grad
    return p - eta * u, u


def teacher(p, records, later):
    a = t.tensor(np.repeat(p, len(masks), axis=0))
    u = t.zeros_like(a)
    for k, item in enumerate(records):
        use = t.tensor(masks[:, k, None])
        h, w = teacher_step(a, u, item)
        a, u = t.where(use, h, a), t.where(use, w, u)
    path = []
    for j in range(4):
        path.append(t.cat([a, u], 1).numpy())
        if j < 3:
            a, u = teacher_step(a, u, later[j])
    return path


def learn(p, data):
    a = p.repeat(len(test), axis=0)
    m = np.zeros_like(a)
    for j, r in enumerate(data):
        ok = masks[test, j, None]
        y, u = update(a, m, r)
        a, m = np.where(ok, y, a), np.where(ok, u, m)
    return np.column_stack([a, m])


def predict(z, x):
    w, b, v, c = split(z)
    return (np.tanh(w @ x.T + b[:, :, None]) * v[:, :, None]).sum(1) + c[:, None]


def invert(p, m, terminal):
    delta = terminal - p[0, obs] + eta * mu * m[0, obs]
    x = delta[:4] / delta[4] if delta[4] != 0 else np.zeros(4)
    w, b, v, c = split(p)
    y = float((np.tanh(w[0] @ x + b[0]) * v[0]).sum() + c[0] + delta[5] / eta)
    return np.r_[x, y], abs(delta[4])


def recover(p, replies, mode, snap):
    a = p.copy()
    m = np.zeros_like(a)
    out = []
    pivots = []
    for j in range(10):
        if mode == "pair" and j < 9:
            a, m = p.copy(), np.zeros_like(p)
        if mode == "pair" and j == 9:
            a, m = update(p, np.zeros_like(p), out[0])
        value, pivot = invert(a, m, replies[j])
        if snap:
            value = np.round(value * 8).clip(-8, 8) / 8
        out.append(value)
        pivots.append(pivot)
        a, m = update(a, m, value)
    return np.array(out), min(pivots)


def joint(state, truth, later, x):
    valid = np.array(evaluation)
    d = np.zeros(len(valid))
    worst = 0
    signs = 0
    a = state[valid]
    for j, r in enumerate(truth):
        ref = r[test[valid]]
        d = np.maximum(d, np.abs(ref - a).max(1))
        pr, gold = predict(a, x), predict(ref, x)
        assert (
            np.isfinite(d).all() and np.isfinite(pr).all() and np.isfinite(gold).all()
        )
        worst = max(worst, float(np.abs(pr - gold).max()))
        signs += int(((pr > 0) != (gold > 0)).sum())
        if j < 3:
            a = np.column_stack(update(a[:, :49], a[:, 49:], later[j]))
    return dict(
        bad_history=int((d > 1e-10).sum()),
        bad_sign=signs,
        max_weight=float(d.max()),
        max_pred=worst,
    )


def main():
    starts, reports = inputs()
    failures = dict.fromkeys(("replay", "prefix64", "prefix16_six", "additive"), 0)
    changed = 0
    peak = 0.0
    assert len(evaluation) == 1003
    for i, (start, replies) in enumerate(zip(starts, reports, strict=True)):
        p, data, later, x = draw(i % 50, i >= 50)
        np.testing.assert_array_equal(p[0], start)
        truth = teacher(p, data, later)
        base = truth[0]
        np.testing.assert_allclose(
            base[prefix][:, obs[:5]], replies, rtol=0, atol=1e-13
        )
        # Reconstruct only from the public initialization and the stored observations.
        recovered = replay_path(start[None, :], replies)
        six = base[prefix][:, obs].astype(np.float16).astype(float)
        low, _ = recover(p, six, "chain", False)
        additive = base[1023] + (~masks[test]).astype(float) @ (
            base[1023 - (1 << np.arange(10))] - base[1023]
        )
        for name, state in dict(
            replay=learn(p, data),
            prefix64=learn(p, recovered),
            prefix16_six=learn(p, low),
            additive=additive,
        ).items():
            result = joint(state, truth, later, x)
            failures[name] += result["bad_history"]
            if name == "prefix64":
                assert result["max_pred"] <= 1e-10
                peak = max(peak, result["max_weight"])
        opposite = data.copy()
        opposite[-1, 3] *= -1
        other = teacher(p, opposite, later)[0]
        np.testing.assert_array_equal(base[single], other[single])
        idx = test[evaluation]
        separated = np.abs(base[idx] - other[idx]).max(axis=1) > 1e-10
        # Every evaluated mask retains at least two lessons. Exactly 509
        # retain the last one, excluding the full prefix and calibration pair.
        np.testing.assert_array_equal(separated, masks[idx, 9])
        assert separated.sum() == 509
        changed += int(separated.sum())
    n = len(starts) * len(evaluation)
    print(n, "histories,", n * 4 * 16, "predictions per method", failures)
    print(
        "Peak state discrepancy",
        peak,
        "changed histories with identical singletons",
        changed,
    )
    assert changed == 50900 and peak <= 1e-10
    assert failures == dict(replay=0, prefix64=0, prefix16_six=100300, additive=99400)


if __name__ == "__main__":
    main()
