"""Same optimizer trace, different results after withdrawing the first example.

Each panel is a finite census. No checkpoint or archived predictions are required.
"""

from itertools import product
import numpy as np
import torch
from verify import draw, teacher_step, eta, mu
from successor import split

assert __debug__
signs = torch.tensor(list(product([-1.0, 1.0], repeat=9)))
B = len(signs)


def output(a):
    w = a[:, :32].view(-1, 8, 4)
    h = torch.tanh(w[:, :, 3] + a[:, 32:40])
    return (h * a[:, 40:48]).sum(1) + a[:, 48]


def gradient_and_tangent(a, row):
    # Differentiate the two components of a single-step gradient w.r.t. each
    # example's own target. Rows of this batch are independent histories.
    a = a.detach().requires_grad_()
    target = row[:, 4].clone().requires_grad_()
    h = torch.tanh(a[:, 3:32:4] * row[:, 3, None] + a[:, 32:40])
    residual = (h * a[:, 40:48]).sum(1) + a[:, 48] - target
    (g,) = torch.autograd.grad(0.5 * residual.square().sum(), a, create_graph=True)
    derivatives = []
    for j in (3, 32):
        (d,) = torch.autograd.grad(g[:, j].sum(), target, retain_graph=True)
        derivatives.append(d)
    return g.detach(), torch.sign(derivatives[0] * derivatives[1])


def replay(bits, initial, targets):
    """Independent NumPy updates after deleting the anchor. No original examples."""
    w = initial.copy()
    m = np.zeros_like(w)
    for j, y in enumerate(targets):
        v, b, o, c = split(w)
        x = np.zeros((len(w), 4))
        x[:, 3] = 2 * ((bits >> j) & 1) - 1
        h = np.tanh(np.einsum("ijk,ik->ij", v, x) + b)
        err = np.einsum("ij,ij->i", o, h) + c - y
        db = err[:, None] * o * (1 - h * h)
        g = np.column_stack(
            ((db[:, :, None] * x[:, None, :]).reshape(B, 32), db, err[:, None] * h, err)
        )
        m = mu * m + g
        w = w - eta * m
    return w, m


def panel(seed):
    p, ds, _, _ = draw(seed, False)
    initial = torch.tensor(p).repeat(B, 1)
    first = torch.tensor(ds[0])
    first[3] = 0.0
    first[4] = 1.0
    z = torch.zeros_like(initial)
    a, u = teacher_step(initial, z, first)
    b, v = initial, z
    bits = np.zeros(B, dtype=np.int64)
    targets = []
    for j in range(9):
        # The target is common to every sign string. Freeze it before deletion.
        target = output(a)[0].item()
        targets.append(target)
        batch = torch.zeros(B, 5)
        batch[:, 3] = signs[:, j]
        batch[:, 4] = target
        grad, slope = gradient_and_tangent(a, batch)
        assert torch.count_nonzero(grad) == 0 and slope.abs().min() == 1
        bits |= (slope.numpy() > 0).astype(np.int64) << j
        old = u
        a, u = teacher_step(a, u, batch)
        assert torch.equal(u, mu * old)
        assert torch.equal(a, a[:1].expand_as(a)) and torch.equal(u, u[:1].expand_as(u))
        b, v = teacher_step(b, v, batch)

    assert np.array_equal(np.sort(bits), np.arange(B))
    w, m = replay(bits, initial.numpy(), targets)
    error = max(abs(w - b.numpy()).max(), abs(m - v.numpy()).max())
    assert error < 1e-10
    scores = output(b).numpy()
    gap = np.diff(np.sort(scores)).min()
    assert gap > 2e-10
    # Only the scalar scores are rounded. A sign-only reader can merge all histories.
    counts = [
        len(np.unique(scores.astype(t))) for t in (np.float64, np.float32, np.float16)
    ]
    assert (scores > 0).all()
    return [gap, error, *counts, scores.min(), scores.max()]


if __name__ == "__main__":
    results = np.array([panel(i) for i in range(50)])
    print("Within each of 50 seeds: one trace, 512 sign strings, one deletion.")
    print(
        "Columns: minimum gap, reconstruction error, FP64/32/16 score counts, min and max scores"
    )
    print("minima:", results.min(0))
    print("maxima:", results.max(0))
    print(
        "Single sign for all scores. FP32 collisions in",
        sum(results[:, 3] < B),
        "seeds.",
    )
