"""Independent dense reference for Tables 14 and 15. Only PyTorch is needed."""
from pathlib import Path
import json
import torch
from reversible import problems, seed, batch, distance, error


def features(x, u):
    return augment(torch.tanh(augment(x) @ u))


def augment(x):
    return torch.cat([x, torch.ones_like(x[..., :1])], -1)


def fit(state, x, y):
    u, w, p = state
    for h, label in zip(features(x, u).transpose(0, 1), y.transpose(0, 1)):
        col = h.unsqueeze(2)
        r = col - p @ col
        r = r - p @ r
        rho = r.norm(dim=1, keepdim=True)
        q = torch.where(rho > .03, r / rho.clamp_min(.03), 0.)
        p = p + q @ q.mT
        w = w + q @ (label[:, None] - col.mT @ w) / rho.clamp_min(.03)
    return u, w, p


def check(n, data, receipt):
    xa, ya, xb, yb, test, ta, tb, follow, tf = data
    g = torch.Generator().manual_seed(seed+30)
    u = torch.randn(4, 128, generator=g).expand(batch, -1, -1) / 3**.5
    initial = u, torch.zeros(batch,129,2), torch.zeros(batch,129,129)
    a = fit(initial, xa[:,:n], ya[:,:n])
    v = torch.nn.functional.normalize(augment(xb[:,0]))
    ub = u + .75 * v.unsqueeze(2) * torch.sin(torch.arange(128,dtype=u.dtype))
    b = fit((ub, a[1], initial[2]), xb[:,:n], yb[:,:n])

    def predict(state):
        return features(test, state[0]) @ state[1]

    pa, pb = predict(a), predict(b)
    clean = predict(fit(a, follow, tf))
    stale = predict(fit((u, a[1], b[2]), follow, tf))
    for k, values in dict(A=error(pa,ta), B=error(pb,tb), obsolete_A=error(pa,tb),
                          obsolete_B=error(pb,ta), stale=distance(stale,clean),
                          change=distance(clean,pa)).items():
        target = torch.tensor([r[k] for r in receipt])
        torch.testing.assert_close(values, target, atol=1e-8, rtol=0.)
    print(n, "examples: independent readout and continuation agree on all", batch, "problems")


if __name__ == "__main__":
    saved = json.loads((Path(__file__).parent/"evidence"/"reversible.json").read_text())
    data = problems()
    for n in (8,160):
        check(n, data, saved["runs"][str(n)])
