from pathlib import Path
from math import factorial
from itertools import product
import json
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

assert __debug__
root = Path(__file__).resolve().parent


def horizons():
    path = root / "01-drift"
    for name in ("serial", "transfer"):
        rows = [
            json.loads(row) for row in (path / f"{name}.jsonl").read_text().splitlines()
        ]
        pairs = [
            (r["m"][1], r["g"][1])
            for r in rows
            if r["m"][0] < r["g"][0] and min(r["m"][1]) < min(r["g"][1])
        ]
        counts = [
            sum(
                any(10 * v <= p * u for u, v in zip(a, b, strict=True))
                for a, b in pairs
            )
            for p in (9, 5)
        ]
        survivors = [sum(t > 1024 for pair in pairs for t in pair[i]) for i in (0, 1)]
        print(
            name,
            len(rows),
            len(pairs),
            sum(len(x) for x, y in pairs),
            counts,
            survivors,
        )
        if name == "serial":
            assert (len(pairs), sum(len(x) for x, y in pairs), counts, survivors) == (
                19,
                95,
                [16, 8],
                [33, 17],
            )
            assert any(
                row["m"][:2] == [370, [380, 4510, 1255, 1280, 247, 114]]
                and row["g"][:2] == [3654, [352, 407, 419, 415, 443, 151]]
                for row in rows
            )
        else:
            assert (len(pairs), counts, survivors) == (6, [3, 3], [17, 15])


def dictionary():
    totals = np.zeros(4, int)
    rows = good = 0
    table = np.load(root / "01-drift/interviews.npz")
    for key, packets, replies in zip(
        *(table[k].tolist() for k in ("truth", "packets", "replies")), strict=True
    ):
        failed = []
        for p, r in zip(packets, replies, strict=True):
            answer = dict(divmod(key[s], 10) for s in p)
            mask = [answer[k] == digit for k, digit in enumerate(r)]
            if not all(mask):
                failed.append((p[7:], r, mask))
                good += sum(mask)
        rows += len(failed)
        scores = np.zeros((4, 70, 70), int)
        for i, (p, r, mask) in enumerate(failed):
            for k, digit in enumerate(r):
                for s in p:
                    scores[0, s, 10 * k + digit] += 1
                    scores[1 if mask[k] else 2, s, 10 * k + digit] += 1
                    scores[3, s, 10 * k + failed[i - 1][1][k]] += 1
        totals += [linear_sum_assignment(-m)[1].tolist() == key for m in scores]
    print("dictionary", rows, good, totals)
    assert (rows, good, totals.tolist()) == (12386, 52138, [50, 50, 0, 0])


def leading_term():
    sys.path.insert(0, str(root / "02-frame"))
    from codec import Codec

    checks = 0
    for q, d, k in product(range(1, 8), [2, 3, 10], [1, 2, 3, 4]):
        degree = (q - 1) * k
        codec = Codec(4 * q * k + 10, q, d, k)
        assert max(j for i, j, m, g, base in codec.groups) == degree + 1
        main = sum(m for i, j, m, g, base in codec.groups if j == degree + 1)
        assert main * factorial(k) ** (q - 1) == factorial(degree) * q * d ** (
            q * k + 1
        ) * (d + 1) ** (q - 1)
        Codec.count.cache_clear()
        checks += 1
    bits = [(11**7 - 2).bit_length()] + [Codec(2**20, 7, 10, k).bits for k in (1, 2, 4)]
    print("leading terms", checks, bits)
    assert bits == [25, 171, 308, 573]


def predictions(views, mask):
    baseline = views[0]
    pulse = views[1:13] - baseline
    rhs = np.vstack((views[13:24] - views[-1], views[-1] - baseline))
    coeff = np.linalg.lstsq(pulse.T, rhs.T, rcond=None)[0]
    tri = np.eye(12)
    for i in range(11):
        tri[i + 1 :, i] = coeff[i + 1 :, i] / coeff[i, i]
    inv = np.linalg.inv(tri)
    intercept = inv @ coeff[:, -1]
    effect = np.zeros(mask.shape)
    for i in range(12):
        effect[:, i] = mask[:, i] * (intercept[i] - effect[:, :i] @ inv[i, :i])
    return baseline + effect @ pulse


def lessons():
    idx = np.arange(4096)
    mask = (idx[:, None] >> np.arange(12)) & 1
    peak = np.zeros(3)
    changed = total = 0
    rejected = 0
    table = np.load(root / "03-state/lessons.npz")
    for records, obs in zip(table["reference"], table["observations"], strict=True):
        for silent, views in enumerate(obs):
            r = records[silent]
            g = np.zeros((12, 12))
            g[np.tril_indices(12, -1)] = r[636:]
            mult = np.zeros_like(mask, dtype=float)
            for i in range(12):
                mult[:, i] = mask[:, i] * (mult[:, :i] @ g[i, :i] - r[624 + i])
            reference = r[:48] + mult @ r[48:624].reshape(12, 48)
            for j, dt in enumerate((np.float64, np.float32, np.float16)):
                rounded = views.astype(dt).astype(float)
                pred = predictions(rounded, mask)
                error = np.max(np.abs(pred[1:-1] - reference[1:-1]))
                assert np.isfinite(error)
                peak[j] = max(peak[j], error)
                if dt == np.float64 and silent:
                    delta = np.max(abs(pred[:2048] - pred[2048:]), axis=1)
                    assert np.array_equal(delta > 1e-10, (idx[:2048] & 1365) != 0)
                    changed += int((delta > 1e-10).sum())
                if dt == np.float16:
                    a = rounded[1:13] - rounded[0]
                    b = np.vstack(
                        (rounded[13:24] - rounded[-1], rounded[-1] - rounded[0])
                    )
                    residual = b.T - a.T @ np.linalg.lstsq(a.T, b.T, rcond=None)[0]
                    rejected += int(np.max(abs(residual)) > 1e-9)
            total += 4094
    print("lessons", total, changed, peak, "FP16 off-span", rejected)
    assert total == 409400 and changed == 100800 and rejected == 100
    assert peak[0] < 1e-10 and 1e-5 < peak[1] < 2e-5 and 0.12 < peak[2] < 0.13


def savepoints():
    data = json.loads((root / "03-state/savepoints.json").read_bytes())
    panel = data["ablation"]
    fields = (
        "step1_live_exact",
        "branch_rb_s2_exact",
        "branch_rel_s2_exact",
        "paired_2x2_complete_exact",
        "branch_rb_s3_exact",
        "branch_rel_s3_exact",
    )
    assert (
        panel["nonterm_trials"],
        panel["nonterm_flen"],
        panel["intervention_period"],
    ) == (16, 32, 16)
    for arm, expected in {
        "normal": [16] * 6,
        "corrupt_saved_frames_only": [16, 0, 16, 0, 16, 16],
        "clear_every_16": [0, 0, 0, 0, 5, 5],
        "permute_occupied_payloads": [0, 0, 0, 0, 5, 5],
    }.items():
        row = panel["arms"][arm]
        assert (
            row["no_gold_teacher_forcing"] and row["counterfactual_past_x_future_2x2"]
        )
        assert [row[k] for k in fields] == [f"{v}/16" for v in expected]
    for k in ("orig_a_all4", "orig_b_all4", "world_c_all4_exact"):
        assert data["composite"][k] == "0/16"
        assert data["composite"]["diagnostic_forced_ops_zero_credit"][k] == "16/16"
    for j in (1, 2):
        assert data["held_out"]["swap_S0_only"][f"rb_q{j}_donor"] == "16/16"
        assert data["held_out"]["disable_stack"][f"rb_q{j}"] == "0/16"
    print("Saved aggregate counts match four conditions, donor and nesting controls.")


if __name__ == "__main__":
    panels = {
        "I": (horizons, dictionary),
        "II": (leading_term,),
        "III": (savepoints, lessons),
    }
    for panel in sys.argv[1:] or panels:
        for check in panels[panel]:
            check()
