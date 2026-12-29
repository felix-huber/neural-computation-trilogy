"""CPU replay of the silent lesson and interrupted fit with a frozen feature map."""
import json
import sys
from pathlib import Path
import torch
from spin_gemma4 import pretrained_features_reversible_8shot as study


def run():
    torch.set_num_threads(2)
    n = 256
    world = study.NonlinearWorld8D()
    other = study.NonlinearWorld8D(domain_seed=20270219)
    phi, info = study.meta_train_feature_space(world)
    phi.eval()
    torch.set_grad_enabled(False)
    data = world.sample_heldout_dense_abc(n, 16, 24, seed=20270316)
    a, b = [phi(data["x_"+k]).double()[:, :8] for k in ("a", "b")]
    q = phi(data["x_test"]).double()
    result = {"torch":str(torch.__version__), "seed":20270316,
              "features":study.param_fingerprint(phi), "rows":[{"id":i} for i in range(n)]}

    def target(split, task, replace=0):
        inputs = data["x_"+split]
        values = world.basis(inputs)
        if replace:
            values[:, :, :replace] = other.basis(inputs)[:, :, :replace]
        return values @ data["alpha_"+task]

    def learner(partial):
        return study.TransactionalRLSReadout(n, 16, 2, ridge_lambda=.003, use_sp=True,
            weight_only_rollback=partial, dtype=torch.float64)

    def save(name, value):
        assert len(value) == n and torch.isfinite(value).all()
        for row, v in zip(result["rows"], value.tolist()):
            row[name] = v

    def error(model, y):
        return study.rlp.relative_l2_error(model.predict(q), y)

    def difference(x, y):
        return (x-y).flatten(1).abs().amax(dim=1)

    for replaced in (1, 0):
        ya, yb = [target(k, k, replaced)[:, :8] for k in ("a","b")]
        ta, tb = [target("test", k, replaced) for k in ("a","b")]
        m = learner(False)
        m.observe_batch(a, ya)
        if not replaced:
            clean = m.predict(q).detach().clone()
        save(f"basis{replaced}_a", error(m,ta))
        m.savepoint(reset_prior=True)
        m.observe_batch(b,yb)
        save(f"basis{replaced}_b", error(m,tb))
        m.rollback()
        save(f"basis{replaced}_restored", error(m,ta))
        if not replaced:
            save("reference_rollback_delta",difference(m.predict(q),clean))

    for partial, label in ((False,"full"),(True,"weights")):
        m = learner(partial)
        m.savepoint(reset_prior=False)
        m.observe_batch(b, torch.zeros_like(yb))
        save(label+"_during", m.weight_matrix().abs().flatten(1).amax(dim=1))
        m.rollback()
        save(label+"_after", m.weight_matrix().abs().flatten(1).amax(dim=1))
        m.observe_batch(a,ya)
        save(label+"_silent",error(m,ta))
        save(label+"_vs_direct",difference(m.predict(q),clean))

        m = learner(partial)
        m.observe_batch(a[:,:4],ya[:,:4])
        before = m.predict(q)
        m.savepoint(reset_prior=True)
        m.observe_batch(b,yb)
        save(label+"_b",error(m,tb))
        m.rollback()
        save(label+"_drift",difference(m.predict(q),before))
        m.observe_batch(a[:,4:],ya[:,4:])
        save(label+"_resumed",error(m,ta))
        save(label+"_resumed_vs_direct",difference(m.predict(q),clean))
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    assert not path.exists()
    result = run()
    with path.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    for k in result["rows"][0]:
        vals = [r[k] for r in result["rows"]]
        print(k,sum(x < .1 for x in vals), min(vals),max(vals))
