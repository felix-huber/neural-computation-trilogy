"""Recheck the sign of guarded random gains on fresh 128-word samples."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from statistics import median

import numpy as np
from serial import replay, root


def evaluate(job):
    panel, seed = job
    file, count = {"serial": ("expanded", 42), "transfer": ("transfer", 17)}[panel]
    rows = [json.loads(line) for line in (root / f"{panel}.jsonl").read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == count
    with np.load(root / f"{file}.npz", allow_pickle=False) as data:
        for row in rows:
            name = row["id"]
            inputs = [data[f"{name}_{key}"] for key in ("v", "w", "bias", "table")]
            for arm in ("m", "g"):
                t95, first = replay(data[f"{name}_{arm}"], *inputs, False, seed=seed)
                assert first <= t95 <= 65536, (name, seed, arm, t95)
                row[arm][0], row[arm][2] = t95, first
    return panel, seed, rows


def reversals(rows):
    return {r["id"] for r in rows if r["g"][0] > r["m"][0] and min(r["g"][1]) < min(r["m"][1])}


if __name__ == "__main__":
    panels = ("serial", "transfer")
    seeds = (72001, 72002, 72003)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(evaluate, product(panels, seeds)))
    for panel in panels:
        original = [json.loads(line) for line in (root / f"{panel}.jsonl").read_text().splitlines()]
        common = reversals(original)
        for group, seed, rows in results:
            if group != panel:
                continue
            ratios = [r["g"][0] / r["m"][0] for r in rows]
            common.intersection_update(reversals(rows))
            print(panel, seed, "gains", sum(x > 1 for x in ratios), "reversals", len(reversals(rows)), "median", round(median(ratios), 4))
        print(panel, "reversals on all four tapes", len(common), sorted(common))
