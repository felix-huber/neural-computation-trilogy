"""Replay a fixed pair of synthetic functions at two support budgets on CPU."""
import argparse
import json
from pathlib import Path
import torch

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
seed = 20261228
batch = 32


def problems():
    g = torch.Generator().manual_seed(seed)

    def draw(n, d):
        return torch.randn(batch, n, d, generator=g)

    for _ in range(3):
        draw(8, 4)
        draw(1, 4)
    for n in (9, 9, 9, 16):
        draw(n, 8)

    def teacher():
        a, b = .45 * draw(3, 12), .5 * draw(1, 12)
        c, d = draw(12, 2) / 12**.5, .25 * draw(1, 2)
        return lambda x: torch.bmm(torch.sin(torch.bmm(x, a) + b), c) + d

    f, g2 = teacher(), teacher()
    xa, xb, test = [.8 * draw(n, 3) for n in (160, 160, 24)]
    follow = .8 * draw(8, 3)
    return xa, f(xa), xb, g2(xb), test, f(test), g2(test), follow, f(follow)


def error(p, y):
    return (p-y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-12)


def distance(x, y):
    return (x-y).abs().flatten(1).amax(dim=1)


def report(n, data):
    from spin_gemma4.reversible_learning_prog import TransactionalTwoLayerFastWeightMLP, clone_scan_state
    xa, ya, xb, yb, test, ta, tb, follow, tf = data

    def new():
        return TransactionalTwoLayerFastWeightMLP(batch, 3, 128, 2, seed=seed+30, dtype=torch.float64)

    learner = new()
    learner.observe_batch(xa[:,:n], ya[:,:n], min_rho=.03)
    a = learner.predict(test)
    direct = new()
    direct.state = clone_scan_state(learner.state)
    learner.savepoint(fresh_subspace=True)
    learner.observe_batch(xb[:,:n], yb[:,:n], w1_shift_scale=.75, min_rho=.03)
    b = learner.predict(test)
    abandoned = learner.state["M1_c"][:,1,0,:129,:129].clone()
    learner.rollback()
    learner.stream_noise_tokens(2000, seed=seed+31)
    restored = learner.predict(test)
    assert all(torch.equal(v,direct.state[k]) for k,v in learner.state.items())
    stale = new()
    stale.state = clone_scan_state(learner.state)
    stale.state["M0_c"][:,1,0,:129,:129] = abandoned
    assert torch.equal(stale.predict(test), restored)
    for model in (learner,direct,stale):
        model.observe_batch(follow, tf, min_rho=.03)
    probe = test
    current = learner.predict(probe)
    assert all(torch.equal(v,direct.state[k]) for k,v in learner.state.items())
    metrics = dict(A=error(a,ta), B=error(b,tb), restored=error(restored,ta),
                   drift=distance(a,restored), continued=distance(current,direct.predict(probe)),
                   stale=distance(current,stale.predict(probe)), change=distance(current,restored),
                   obsolete_A=error(a,tb), obsolete_B=error(b,ta))
    assert all(torch.isfinite(v).all() for v in metrics.values())
    rows = [dict(index=i, **{k:float(v[i]) for k,v in metrics.items()}) for i in range(batch)]
    flags = torch.stack([metrics[k] < .1 for k in ("A","B","restored")])
    print(n,flags.sum(1).tolist(),int(flags.all(0).sum()),[(k,float(v.mean()),int((v>0).sum())) for k,v in metrics.items()],flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    path = p.parse_args().output
    assert not path.exists()
    with torch.inference_mode():
        data = problems()
        result = dict(seed=seed, torch=str(torch.__version__), runs={n:report(n,data) for n in (8,160)})
        with path.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
