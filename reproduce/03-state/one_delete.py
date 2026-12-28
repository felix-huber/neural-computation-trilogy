"""A scalar hardtanh learner. All operations in the exact proof stay away from the kinks."""

from fractions import Fraction as F
import itertools, torch
import torch.nn.functional as fn

assert __debug__
P = (F(1, 2), 1)
R = (F(1, 2), F(-3, 4))


def step(w, x, y):
    z = x * w
    assert abs(z) != 1
    score = max(-1, min(1, z))
    loss = F(1, 2) * (score - y) ** 2
    grad = (score - y) * x if abs(z) < 1 else 0
    return w - grad, (w, score, loss, grad, w - grad)


def block(w, b, delete=False):
    obs = []
    for x, y in ([P] if not delete else []) + [(3 + b, 1), R]:
        w, t = step(w, x, y)
        obs.append(t)
    return w, obs


normal = block(0, 0)[1]
for b in (0, 1):
    assert block(0, b) == (0, normal)
    assert block(0, b, True)[0] == 3 + b
    for w in (3, 4):
        assert block(w, b)[0] == w
print(
    "Exact rational transition checks pass for both signs and every reachable block-entry state."
)
print(
    "Original trace (before, score, loss, gradient, after)",
    [list(map(str, t)) for t in normal],
)
print(
    "Single deletion gives state 3 or 4. Query 1/8 yields 3/8 or 1/2, threshold 7/16."
)
torch.set_num_threads(1)


def test(m, dtype, mutate=False):
    bits = torch.tensor(list(itertools.product([0, 1], repeat=m)), dtype=dtype)
    n = len(bits)
    # Column 0 is intact. Column j+1 omits only the first example in block j.
    w = torch.zeros((n, m + 1), dtype=dtype)
    for j in range(m):
        for i, (x, y) in enumerate(
            ((0.5, 1.0), (3.0 + bits[:, j : j + 1], 1.0), (0.5, -0.75))
        ):
            a = w.detach().requires_grad_()
            pred = a * x if mutate else fn.hardtanh(a * x)
            loss = (pred - y).square() * 0.5
            (g,) = torch.autograd.grad(loss.sum(), a)
            for t in (w, pred, loss, g):
                assert torch.equal(t[:, 0], t[0, 0].expand(n)), "original traces differ"
            w = w - g
            if i == 0:
                w[:, j + 1] = a[:, j + 1].detach()
    assert (w[:, 0] == 0).all()
    scores = fn.hardtanh(w[:, 1:] * 0.125)
    assert torch.equal(scores, (3 + bits) / 8)
    binary = scores > 7 / 16
    assert torch.equal(binary, bits.bool())
    print(
        dtype,
        "histories",
        n,
        "one-deletion comparisons",
        scores.numel(),
        "errors",
        int((binary != bits).sum()),
        "min threshold margin",
        float((scores - 7 / 16).abs().min()),
    )


for dtype in (torch.float16, torch.float32, torch.float64):
    test(12, dtype)
try:
    test(2, torch.float64, True)
except AssertionError as why:
    assert str(why) == "original traces differ"
    print("Removing saturation breaks trace equality as expected.")
else:
    raise AssertionError("mutation survived")
