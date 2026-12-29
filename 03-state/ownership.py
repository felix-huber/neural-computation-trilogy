"""Forced-operation comparison of two memory scans on the same addresses."""

import argparse
import json
from pathlib import Path

import torch
from scripts import profile_tsblock_125m_4k as profile
from scripts import run_stateformer_125m_6arm_h100 as trainer
from scripts.triton_hash_kolmo_scan import (
    _entmax15_binary_closed,
    _hash_kolmo4t_use_triton,
)
from src.spin_gemma4.triton_delta_hash_4t import (
    _delta_hash_kolmo4t_use_triton,
    delta_hash_kolmo4t_scan,
)

BUCKETS = 32


def cases(width, basis):
    model = profile._SWA512Model(
        32,
        768,
        1,
        12,
        128,
        with_ts=True,
        hash_kolmo=True,
        hash_tied_tx=True,
        hash_local_wg=True,
        hash_iso_gates=True,
        hash_residual_tx=True,
        hash_write_lags=(1, 2),
        n_buckets=BUCKETS,
        d_key=width,
    )
    layer = model.tx
    assert layer.dm == 32 and layer.write_lag_idx.tolist() == [0, 1]
    ids = torch.arange(4096).view(1, -1)
    raw = basis(ids, width, torch.float32)
    buckets, keys, _ = layer._compute_bucket_lags(raw, None)
    address = buckets[0, 2:, 1, 1]
    key = keys[0, 2:, 1]
    cosine = key @ key[0]
    for same, orthogonal in [(False, False), (True, True), (True, False)]:
        keep = (address == address[0]) == same
        keep &= (
            (cosine.abs() < 0.00001)
            if orthogonal
            else ((cosine > 0.10) & (cosine < 0.30))
        )
        b = int(torch.where(keep)[0][0])
        yield b, key[[0, b]], address[[0, b]]


def run(key, bucket, write, op, weak=False):
    with torch.device(key.device):
        return evaluate(key, bucket, write, op, weak)


def evaluate(key, bucket, write, op, weak):
    if key.is_cuda:
        assert _hash_kolmo4t_use_triton(key) and _delta_hash_kolmo4t_use_triton(key)
    steps = [0, 0, 1, 1, 0, 1, 1, 1]
    k = key[steps].view(1, 8, 1, -1)
    b = bucket[steps].view(1, 8, 1)
    kl = k.expand(-1, -1, 3, -1).contiguous()
    bl = b.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous()
    tr = torch.zeros(1, 8, 1, 3)
    tr[..., 1] = 1
    v = torch.zeros(1, 8, 1, 32)
    v[0, 0, 0, 0], v[0, 2, 0, 0] = 7, 2
    beta = torch.tensor(
        [1.0, 0.0, float(write), 0.0, 0.0, 0.0, float(weak) / 32, 0.0]
    ).view(1, 8, 1)
    v[0, 6, 0, 0] = 32
    sp = torch.eye(4)[[0, 1, 0, op, 0, 0, 0, 0]].unsqueeze(0)
    hits, tags = trainer._FUSED_HASH_TAG_HITS(
        kl, bl, b, beta, torch.zeros(1, 1, BUCKETS, k.shape[-1]), torch.tensor([1])
    )

    def scan(payload, router, rate=beta):
        planes = [torch.zeros(1, 1, BUCKETS, payload.shape[-1]) for _ in range(6)]
        return trainer._FUSED_HASH_KOLMO_SCAN(
            bl, b, payload, rate, router, sp, torch.tensor([[1.0, 0.0, 0.0]]), *planes
        )

    read, depth, live, *_ = scan(v, tr * hits)
    assert depth.tolist() == [[1.0, 0.0, 0.0]]
    linear, state = delta_hash_kolmo4t_scan(
        bl, b, kl.unsqueeze(2), k, v, beta, tr, sp, BUCKETS
    )
    owners = scan(k, tr, (beta > 0.05).float())[0]
    gate = _entmax15_binary_closed(16 * ((owners * k).sum(-1) - 0.70))
    joint = scan(v, tr * gate.unsqueeze(-1))[0]

    def queries(t):
        return t[0, [4, 5, 7], 0, 0].tolist()

    return {
        "tagged": queries(read),
        "matrix": queries(linear),
        "joint": queries(joint),
        "payload_after_suffix": float(live[0, 0, bucket[0], 0]),
        "tag_is_a": bool(torch.equal(tags[0, 0, bucket[0]], key[0])),
    }, state


@torch.no_grad()
def replay(device):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rows = []
    for width in (64, 32):
        for source, basis in [
            ("profile", profile.hash_rademacher_basis),
            ("trainer", trainer._hash_rademacher_basis),
        ]:
            for b, key, bucket in cases(width, basis):
                key, bucket = key.to(device), bucket.to(device)
                same = bool(bucket[0] == bucket[1])
                control, s0 = run(key, bucket, False, 2)
                base, t0 = run(key, bucket, False, 2, True)
                weak, t1 = run(key, bucket, True, 2, True)
                assert all(torch.equal(t0[k], t1[k]) for k in t0)
                assert weak["matrix"] == base["matrix"]
                assert weak["joint"] == base["joint"] == [7, 0, 0]
                assert base["tagged"] == [7, 0, 0]
                assert weak["tagged"] == ([0, 7, 7.78125] if same else [7, 0, 1])
                rollback, s1 = run(key, bucket, True, 2)
                release, _ = run(key, bucket, True, 3)
                assert all(torch.equal(s0[k], s1[k]) for k in s0)
                assert (
                    control["tagged"] == [7, 0, 0]
                    and rollback["payload_after_suffix"] == 7
                )
                assert rollback["tagged"] == ([0, 7, 7] if same else [7, 0, 0])
                assert rollback["tag_is_a"] != same
                assert rollback["joint"] == control["joint"] == [7, 0, 0]
                assert (
                    release["joint"]
                    == release["tagged"]
                    == ([0, 2, 2] if same else [7, 2, 2])
                )
                dot = float(key[0] @ key[1])
                assert rollback["matrix"] == control["matrix"]
                assert torch.allclose(
                    torch.tensor(rollback["matrix"][:2]),
                    torch.tensor([7.0, 7 * dot if same else 0.0]),
                    atol=2e-6,
                )
                rows.append(
                    {
                        "width": width,
                        "source": source,
                        "ids": [0, b],
                        "buckets": bucket.tolist(),
                        "cosine": dot,
                        "without_write": control,
                        "rollback": rollback,
                        "release": release,
                        "weak_control": base,
                        "weak_rollback": weak,
                    }
                )
    return {"device": device, "torch": str(torch.__version__), "rows": rows}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    result = replay(args.device)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
