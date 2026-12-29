"""Intervene on the common left factor of each guarded edit."""
from concurrent.futures import ProcessPoolExecutor
import json
from statistics import median

import numpy as np
from serial import replay, root


def evaluate(job):
    panel, r = job
    archive, seed = {"serial": ("expanded", 99991225), "transfer": ("transfer", 2026122599)}[panel]
    with np.load(root / f"{archive}.npz", allow_pickle=False) as data:
        name = r["id"]
        m, g, v, w, bias, table = [data[f"{name}_{a}"] for a in ("m", "g", "v", "w", "bias", "table")]
    if np.array_equal(m, g):
        return [name, r["m"][:2], r["g"][:2], r["m"][:2], r["m"][:2]]
    x, y = [np.hstack(list(a)).astype(np.float64) for a in (m, g)]
    solution, _, rank, _ = np.linalg.lstsq(x.T, y.T, rcond=None)
    assert rank == x.shape[0]
    factor = solution.T
    np.testing.assert_allclose(factor @ m, g, rtol=1e-6, atol=1e-7)
    u, s, vt = np.linalg.svd(factor)
    rotation = u @ vt
    stretch = (vt.T * s) @ vt
    assert np.linalg.det(rotation) > 0 and min(s) > 0
    np.testing.assert_allclose(rotation @ stretch, factor, atol=1e-12)

    def test(mat):
        t, _ = replay(mat, v, w, bias, table, False, seed=seed)
        steps = replay(mat, v, w, bias, table, True)
        assert t <= 65536 and min(steps) <= 16384, (name, t, steps)
        return [t, steps]

    return [name, r["m"][:2], r["g"][:2], test(rotation @ m), test(stretch @ m)]


if __name__ == "__main__":
    for panel in ("serial", "transfer"):
        rows = [json.loads(line) for line in (root / f"{panel}.jsonl").read_text().splitlines()]
        with ProcessPoolExecutor(max_workers=3) as pool:
            cases = list(pool.map(evaluate, [(panel, r) for r in rows]))
        def flips(i):
            return {r[0] for r in cases if r[i][0] > r[1][0] and min(r[i][1]) < min(r[1][1])}
        for i in (2, 3, 4):
            print(panel, i, "gains", sum(r[i][0] > r[1][0] for r in cases), "median", round(median(r[i][0]/r[1][0] for r in cases), 4), "flips", len(flips(i)), "retained", len(flips(i) & flips(2)), flush=True)
        for case in cases:
            if case[0] in flips(2):
                print(json.dumps(case))
