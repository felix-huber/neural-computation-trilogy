"""Exact integer interval certificate at stored weights for 100,000 steps."""

from pathlib import Path
import math, itertools, torch, numpy as np

assert __debug__
path = Path(__file__).parent / "certificate/weights.pt"
with torch.serialization.safe_globals(
    [
        np._core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        np.dtypes.Int64DType,
        np.dtypes.Int32DType,
    ]
):
    raw = torch.load(path, map_location="cpu", weights_only=True)
ws = raw["state_dict"]
T = raw["step_table"]
scale = 10**30


def iv(x):
    rs = [float(a).as_integer_ratio() for a in x]
    denom = max(b for a, b in rs)
    assert all(denom % b == 0 for a, b in rs)
    v = tuple(a * (denom // b) for a, b in rs)
    assert any(v)
    return v


def hamilton(p, q):
    a, b, c, d = p
    e, f, g, h = q
    return (
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    )


def conj(q):
    a, b, c, d = q
    return (a, -b, -c, -d)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def lo(a, b):
    # floor of 10^30 |dot|/sqrt(product), rounded outwards for the negative case.
    p = dot(a, b)
    n = math.isqrt(p * p * scale * scale // (dot(a, a) * dot(b, b)))
    return n if p >= 0 else -n - 1


C, L, R = (
    [[iv(x) for x in row] for row in ws[k]]
    for k in ("init_raw", "gen_ql_raw", "gen_qr_raw")
)
assert (
    len(C) == 24 and len(L) == len(R) == 3 and all(len(row) == 8 for row in C + L + R)
)
sign = ws["gen_sign_logit"].numpy().reshape(3, 8)
assert (sign != 0).all()


def blocks(s, a):
    return advance(C[s], a)


def advance(state, a):
    out = []
    for i, (x, l, r) in enumerate(zip(state, L[a], R[a], strict=True)):
        if sign[a, i] < 0:
            x = x[:3] + (-x[3],)
        out.append(hamilton(hamilton(l, x), conj(r)))
    return out


def dist2(x, y, lower=False):
    return 2 * sum(scale - lo(p, q) - int(lower) for p, q in zip(x, y, strict=True))


sep = min(dist2(x, y, True) for x, y in itertools.combinations(C, 2))
err, s0, a0 = max(
    (dist2(blocks(s, a), C[T[s, a]]), s, a) for s in range(24) for a in range(3)
)
m = math.isqrt((sep - 1) // (4 * err))
assert 4 * m * m * err < sep <= 4 * (m + 1) ** 2 * err
assert m == 1722
bad = dist2(blocks(0, 0), C[(T[0, 0] + 1) % 24], True)
assert 4 * bad >= sep
print(
    "Integer denominator",
    scale,
    "min sep^2 >= numerator",
    sep,
    "max defect^2 <= numerator",
    err,
)
print(
    "Limiting edge",
    s0,
    a0,
    "defect <=",
    math.sqrt(err / scale),
    "radius >=",
    math.sqrt(sep / (4 * scale)),
    "stride",
    m,
)
print(
    "Bad target control rejected. Re-centering operations before last token at N=262145:",
    262144 // m,
    flush=True,
)


# Independent direct quaternions via left and right multiplication matrices.
def mul(z, side):
    a, b, c, d = z
    return [
        [a, -b, -c, -d],
        [b, a, -side * d, side * c],
        [c, side * d, a, -side * b],
        [d, -side * c, side * b, a],
    ]


def certify():
    dtype = np.float64
    W = [ws[k].numpy().astype(dtype) for k in ("init_raw", "gen_ql_raw", "gen_qr_raw")]
    c, l, r = [z / np.linalg.norm(z, axis=-1, keepdims=True) for z in W]
    r[:, :, 1:] *= -1
    M = np.zeros((3, 8, 4, 4), dtype=dtype)
    for a, i in itertools.product(range(3), range(8)):
        M[a, i] = np.array(mul(r[a, i], -1), dtype=dtype) @ np.array(
            mul(l[a, i], 1), dtype=dtype
        )
        M[a, i, :, 3] *= np.sign(sign[a, i])
    # Discovery only. Fit nearby auxiliary centers. Their construction is untrusted.
    eye = np.eye(96).reshape(24, 4, 96)
    cols = []
    for i in range(8):
        A = np.concatenate(
            [(M[a, i] @ eye - eye[T[:, a]]).reshape(96, 96) for a in range(3)]
        )
        lam, Q = np.linalg.eigh(A.T @ A)
        col = Q @ ((Q.T @ c[:, i].ravel()) / (1 + 1e8 * lam))
        cols.append(col.reshape(24, 4))
    aux = np.stack(cols, axis=1)
    aux /= np.linalg.norm(aux, axis=2, keepdims=True)
    # Exact checker. Integer vectors with implicit normalization.
    Z = [
        [tuple(round(float(a) * 10**12) for a in block) for block in row] for row in aux
    ]
    assert len(Z) == 24 and all(len(row) == 8 for row in Z)
    assert all(any(v) for row in Z for v in row)

    def verify(z):
        # All constants expressed in millionths. Require strict margin.
        assert 4 * 1814000**2 * scale < sep * 10**12
        assert max(dist2(C[s], z[s]) for s in range(24)) * 10**12 < 5800**2 * scale

        def descend(x, s, depth):
            if depth and dist2(x, z[s]) * 10**12 <= (18 * depth) ** 2 * scale:
                return 1, 1, depth
            assert depth < 10, "a prefix was left uncovered"
            results = [descend(advance(x, a), T[s, a], depth + 1) for a in range(3)]
            return (
                1 + sum(v[0] for v in results),
                sum(v[1] for v in results),
                max(v[2] for v in results),
            )

        counts = [descend(z[s], s, 0) for s in range(24)]
        # Every proper prefix shorter than ten is covered by the one-step bound.
        assert (
            max(
                dist2(advance(z[s], a), z[T[s, a]]) for s in range(24) for a in range(3)
            )
            * 10**12
            < 34**2 * scale
        )
        assert 2 * 5800 + 100000 * 18 + 9 * 34 < 1814000
        return (
            sum(r[0] - 1 for r in counts),
            sum(r[1] for r in counts),
            max(r[2] for r in counts),
        )

    observed = verify(Z)
    assert observed == (1311, 898, 10)
    print("Checked nonempty prefixes, leaves, maximum depth:", observed)
    try:
        verify(C)  # Original centers are close but do not discharge this certificate.
    except AssertionError as why:
        assert "uncovered" in str(why)
        print("Original centers as auxiliary witnesses rejected on tree coverage.")
    else:
        raise AssertionError("invalid witness not detected")
    print(
        "Certified stride",
        100000,
        "resets before last token",
        262144 // 100000,
        flush=True,
    )


certify()
