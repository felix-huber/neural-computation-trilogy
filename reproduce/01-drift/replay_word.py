from pathlib import Path
import numpy as np
import torch

if not __debug__:
    raise RuntimeError("Run without -O")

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
word = "001001001001200110010012001110022001110022111012221222122212220222121212"


def normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def multiply(p, q):
    a, u = p[:, :1], p[:, 1:]
    b, v = q[:, :1], q[:, 1:]
    return np.concatenate(
        [a * b - (u * v).sum(axis=1, keepdims=True), a * v + b * u + np.cross(u, v)],
        axis=1,
    )


for dtype in (np.float32, np.float64):
    weights = {
        k: v.detach().numpy().astype(dtype) for k, v in raw["state_dict"].items()
    }
    centers = normalize(weights["init_raw"])
    left = normalize(weights["gen_ql_raw"])
    right = normalize(weights["gen_qr_raw"])
    right[:, :, 1:] *= -1
    state = 0
    visited = set()
    margins = []
    projected = np.full((24, 3), -1, dtype=int)
    for symbol in map(int, word):
        visited.add((state, symbol))
        x = centers[state].copy()
        x[:, 3] *= np.where(weights["gen_sign_logit"][symbol].reshape(-1) >= 0, 1, -1)
        update = multiply(multiply(left[symbol], x), right[symbol])
        dist = np.linalg.norm((centers - update).reshape(24, 32), axis=1)
        nxt = int(dist.argmin())
        assert (dist == dist[nxt]).sum() == 1
        assert nxt == raw["step_table"][state, symbol]
        projected[state, symbol] = nxt
        scores = (centers * centers[nxt]).sum(axis=(1, 2))
        margins.append(scores[nxt] - np.delete(scores, nxt).max())
        assert update.dtype == dtype and scores.dtype == dtype
        state = nxt
    assert len(visited) == 72 and state == 0 and min(margins) > 6.55
    print(
        dtype.__name__,
        "72/72 transitions and decoded centers, minimum margin",
        min(margins),
    )

    matrices = np.empty((3, 8, 4, 4), dtype=dtype)
    for symbol in range(3):
        for axis in range(4):
            x = np.zeros_like(centers[0])
            x[:, axis] = 1
            x[:, 3] *= np.sign(weights["gen_sign_logit"][symbol].reshape(-1))
            matrices[symbol, :, :, axis] = multiply(
                multiply(left[symbol], x), right[symbol]
            )
    states = np.repeat(centers[0:1], 4, axis=0)
    truth = np.zeros(4, dtype=int)
    snapped = truth.copy()
    first = np.zeros(4, dtype=int)
    periodic = states.copy()
    count = 0
    for t in range(262145):
        symbols = [0, 1, 2, 2 if t == 0 else (0, 2, 1, 1)[(t - 1) % 4]]
        states = (matrices[symbols] @ states[..., None])[..., 0]
        truth = raw["step_table"][truth, symbols]
        periodic = (matrices[symbols] @ periodic[..., None])[..., 0]
        labels = (periodic.reshape(4, 32) @ centers.reshape(24, 32).T).argmax(axis=1)
        assert np.array_equal(labels, truth)
        if (t + 1) % 100000 == 0:
            periodic = centers[labels]
            count += 1
        snapped = projected[snapped, symbols]
        assert (snapped == truth).all()
        predicted = (states.reshape(4, 32) @ centers.reshape(24, 32).T).argmax(axis=1)
        first[(first == 0) & (predicted != truth)] = t + 1
    print("stride=100000 all prefixes agree", dtype.__name__, "resets per word", count)
    assert count == 2
    assert not first[:3].any() and 0 < first[3] <= 262145
    assert truth[3] == 22 and predicted[3] == 7
    print(
        dtype.__name__,
        "first errors (0 means none)",
        first,
        "reference",
        truth,
        "continuous",
        predicted,
        "projected",
        snapped,
    )
