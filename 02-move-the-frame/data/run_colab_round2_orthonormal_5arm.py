from __future__ import annotations

import argparse
import io
import json
import math
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from triton_spindeltaswap import spindeltaswap_scan

PREFIXES = ["ax", "bx", "cx", "dx", "ex", "fx", "gx", "hx"]
SUFFIXES = ["_0", "_1", "_2", "_3", "_4", "_5", "_6", "_7"]
DIGITS_HI = ["1", "2", "3", "4", "5", "6", "7", "8"]
DIGITS_LO = ["1", "2", "3", "4", "5", "6", "7", "8"]
SYNTAX_TOKS = ["<pad>", "=", ",", "\n", "print", "(", ")", "#", "nop"]

VOCAB: list[str] = list(SYNTAX_TOKS) + PREFIXES + SUFFIXES + DIGITS_HI + [f"lo_{d}" for d in DIGITS_LO]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

ALL_VARS = [(p, s) for p in PREFIXES for s in SUFFIXES]
TRAIN_VARS = [(p, s) for i, p in enumerate(PREFIXES) for j, s in enumerate(SUFFIXES) if (i + j) % 2 == 0]
TEST_VARS = [(p, s) for i, p in enumerate(PREFIXES) for j, s in enumerate(SUFFIXES) if (i + j) % 2 == 1]
assert len(TRAIN_VARS) == 32 and len(TEST_VARS) == 32 and set(TRAIN_VARS).isdisjoint(set(TEST_VARS))

ALL_VALS = [(h, l) for h in DIGITS_HI for l in DIGITS_LO]
TRAIN_VALS = [(h, l) for i, h in enumerate(DIGITS_HI) for j, l in enumerate(DIGITS_LO) if (i + j) % 2 == 0]
TEST_VALS = [(h, l) for i, h in enumerate(DIGITS_HI) for j, l in enumerate(DIGITS_LO) if (i + j) % 2 == 1]
assert len(TRAIN_VALS) == 32 and len(TEST_VALS) == 32 and set(TRAIN_VALS).isdisjoint(set(TEST_VALS))
assert {h for h, _ in TRAIN_VALS} == set(DIGITS_HI) and {l for _, l in TRAIN_VALS} == set(DIGITS_LO)
assert {h for h, _ in TEST_VALS} == set(DIGITS_HI) and {l for _, l in TEST_VALS} == set(DIGITS_LO)


def var_str(v: tuple[str, str]) -> str:
    return v[0] + v[1]


def val_int(v: tuple[str, str]) -> int:
    return int(v[0] + v[1])


def val_to_idx(v: tuple[str, str]) -> int:
    return DIGITS_HI.index(v[0]) * 8 + DIGITS_LO.index(v[1])


def exec_cpython_multi(src: str) -> list[int]:
    buf = io.StringIO()
    ns: dict[str, Any] = {}
    with redirect_stdout(buf):
        exec(compile(src, "<r2>", "exec"), ns, ns)
    return [int(ln.strip()) for ln in buf.getvalue().strip().splitlines() if ln.strip()]


def build_kron_bank(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    Q1, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    Q2, _ = torch.linalg.qr(torch.randn(8, 8, generator=g))
    bank_left = torch.zeros(VOCAB_SIZE, 16)
    bank_right = torch.zeros(VOCAB_SIZE, 8)
    for i, p in enumerate(PREFIXES):
        bank_left[TOK2ID[p]] = Q1[i]
    for i, h in enumerate(DIGITS_HI):
        bank_left[TOK2ID[h]] = Q1[8 + i]
    for j, s in enumerate(SUFFIXES):
        bank_right[TOK2ID[s]] = Q2[j]
    for j, l in enumerate(DIGITS_LO):
        bank_right[TOK2ID[f"lo_{l}"]] = Q2[j]
    return bank_left, bank_right


def kron_pair_vecs(toks: torch.Tensor, bank_left: torch.Tensor, bank_right: torch.Tensor) -> torch.Tensor:
    prev = F.pad(toks[:, :-1], (1, 0), value=0)
    vl = bank_left[prev]
    vr = bank_right[toks]
    kp = torch.einsum("bli,blj->blij", vl, vr).reshape(toks.shape[0], toks.shape[1], 128)
    return kp


def encode_stmt_tokens(stmt_type: str, a: tuple[str, str], b: Any) -> list[int]:
    if stmt_type == "SET":
        return [TOK2ID[a[0]], TOK2ID[a[1]], TOK2ID["="], TOK2ID[b[0]], TOK2ID[f"lo_{b[1]}"], TOK2ID["\n"]]
    if stmt_type == "SWAP":
        return [
            TOK2ID[a[0]], TOK2ID[a[1]], TOK2ID[","], TOK2ID[b[0]], TOK2ID[b[1]],
            TOK2ID["="],
            TOK2ID[b[0]], TOK2ID[b[1]], TOK2ID[","], TOK2ID[a[0]], TOK2ID[a[1]],
            TOK2ID["\n"],
        ]
    if stmt_type == "COPY":
        return [TOK2ID[a[0]], TOK2ID[a[1]], TOK2ID["="], TOK2ID[b[0]], TOK2ID[b[1]], TOK2ID["\n"]]
    if stmt_type == "NOP":
        return [TOK2ID["#"], TOK2ID["nop"], TOK2ID["\n"]]
    raise ValueError(stmt_type)


def encode_query_tokens(v: tuple[str, str], ans: tuple[str, str] | None = None) -> list[int]:
    base = [TOK2ID["print"], TOK2ID["("], TOK2ID[v[0]], TOK2ID[v[1]], TOK2ID[")"], TOK2ID["#"]]
    if ans is not None:
        base += [TOK2ID[ans[0]], TOK2ID[f"lo_{ans[1]}"], TOK2ID["\n"]]
    return base


def sample_compositional_program(
    rng: np.random.Generator,
    var_pool: list[tuple[str, str]],
    val_pool: list[tuple[str, str]],
    *,
    n_vars: int,
    n_ops: int,
    require_non_trivial: bool = False,
    verify_exec: bool = False,
) -> dict[str, Any]:
    for _ in range(64):
        chosen = [var_pool[int(i)] for i in rng.choice(len(var_pool), size=n_vars, replace=False)]
        init_vals = [val_pool[int(i)] for i in rng.choice(len(val_pool), size=n_vars, replace=False)]
        toks: list[int] = []
        src_lines: list[str] = []
        env: dict[tuple[str, str], tuple[str, str]] = {}
        env_noswap: dict[tuple[str, str], tuple[str, str]] = {}
        env_nocopy: dict[tuple[str, str], tuple[str, str]] = {}
        first_val = init_vals[0]
        last_val = init_vals[-1]
        last_swap: tuple[tuple[str, str], tuple[str, str]] | None = None

        for v, val in zip(chosen, init_vals):
            toks.extend(encode_stmt_tokens("SET", v, val))
            src_lines.append(f"{var_str(v)} = {val_int(val)}")
            env[v] = val
            env_noswap[v] = val
            env_nocopy[v] = val

        for _ in range(n_ops):
            r = rng.random()
            if r < 0.08:
                toks.extend(encode_stmt_tokens("NOP", chosen[0], chosen[0]))
                src_lines.append("# nop")
            elif r < 0.60:
                a, b = [chosen[int(i)] for i in rng.choice(n_vars, size=2, replace=False)]
                toks.extend(encode_stmt_tokens("SWAP", a, b))
                src_lines.append(f"{var_str(a)}, {var_str(b)} = {var_str(b)}, {var_str(a)}")
                env[a], env[b] = env[b], env[a]
                env_nocopy[a], env_nocopy[b] = env_nocopy[b], env_nocopy[a]
                last_swap = (a, b)
            elif r < 0.82:
                a, b = [chosen[int(i)] for i in rng.choice(n_vars, size=2, replace=False)]
                cand = dict(env)
                cand[a] = cand[b]
                if len(set(cand.values())) >= 2:
                    toks.extend(encode_stmt_tokens("COPY", a, b))
                    src_lines.append(f"{var_str(a)} = {var_str(b)}")
                    env[a] = env[b]
                    env_noswap[a] = env_noswap[b]
                else:
                    toks.extend(encode_stmt_tokens("SWAP", a, b))
                    src_lines.append(f"{var_str(a)}, {var_str(b)} = {var_str(b)}, {var_str(a)}")
                    env[a], env[b] = env[b], env[a]
                    env_nocopy[a], env_nocopy[b] = env_nocopy[b], env_nocopy[a]
                    last_swap = (a, b)
            else:
                v = chosen[int(rng.integers(0, n_vars))]
                val = val_pool[int(rng.integers(0, len(val_pool)))]
                toks.extend(encode_stmt_tokens("SET", v, val))
                src_lines.append(f"{var_str(v)} = {val_int(val)}")
                env[v] = val
                env_noswap[v] = val
                env_nocopy[v] = val
                last_val = val

        env_lswap = dict(env_noswap)
        if last_swap is not None:
            env_lswap[last_swap[0]], env_lswap[last_swap[1]] = env_lswap[last_swap[1]], env_lswap[last_swap[0]]

        if require_non_trivial:
            if env == env_noswap or env == env_lswap:
                continue
            if all(env[v] == last_val for v in chosen) or all(env[v] == first_val for v in chosen):
                continue

        q_order = [chosen[int(i)] for i in rng.permutation(n_vars)]
        if verify_exec:
            src = "\n".join(src_lines + [f"print({var_str(v)})" for v in q_order])
            assert exec_cpython_multi(src) == [val_int(env[v]) for v in q_order]

        return {
            "body_toks": toks,
            "q_order": q_order,
            "env": env,
            "env_noswap": env_noswap,
            "env_nocopy": env_nocopy,
            "env_lswap": env_lswap,
            "first_val": first_val,
            "last_val": last_val,
        }
    raise RuntimeError("Failed to sample non-trivial compositional program")


def sample_a21_unseen_twin(
    rng: np.random.Generator,
    var_pool: list[tuple[str, str]],
    val_pool: list[tuple[str, str]],
    *,
    n_vars: int = 6,
    n_ops: int = 128,
    pos_mode: str = "mid",
    verify_exec: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chosen = [var_pool[int(i)] for i in rng.choice(len(var_pool), size=n_vars, replace=False)]
    init_vals = [val_pool[int(i)] for i in rng.choice(len(val_pool), size=n_vars, replace=False)]
    if pos_mode == "early":
        flip_idx = 0
    elif pos_mode == "mid":
        flip_idx = n_ops // 2
    elif pos_mode == "uniform":
        flip_idx = int(rng.integers(0, n_ops - 1))
    else:
        raise ValueError(pos_mode)
    pre_ops = [tuple(chosen[int(j)] for j in rng.choice(n_vars, size=2, replace=False)) for _ in range(flip_idx)]
    suf_ops = [tuple(chosen[int(j)] for j in rng.choice(n_vars, size=2, replace=False)) for _ in range(n_ops - flip_idx - 1)]
    mid_a = (chosen[0], chosen[1])
    mid_b = (chosen[2], chosen[3])

    def build_one(mid_pair: tuple[tuple[str, str], tuple[str, str]]) -> dict[str, Any]:
        toks: list[int] = []
        src_lines: list[str] = []
        env = {v: val for v, val in zip(chosen, init_vals)}
        for v, val in zip(chosen, init_vals):
            toks.extend(encode_stmt_tokens("SET", v, val))
            src_lines.append(f"{var_str(v)} = {val_int(val)}")
        for a, b in pre_ops + [mid_pair] + suf_ops:
            toks.extend(encode_stmt_tokens("SWAP", a, b))
            src_lines.append(f"{var_str(a)}, {var_str(b)} = {var_str(b)}, {var_str(a)}")
            env[a], env[b] = env[b], env[a]
        q_order = list(chosen)
        if verify_exec:
            src = "\n".join(src_lines + [f"print({var_str(v)})" for v in q_order])
            assert exec_cpython_multi(src) == [val_int(env[v]) for v in q_order]
        return {"body_toks": toks, "q_order": q_order, "env": env, "flip_idx": flip_idx}

    pa, pb = build_one(mid_a), build_one(mid_b)
    assert len(pa["body_toks"]) == len(pb["body_toks"])
    assert pa["body_toks"][: 6 * n_vars] == pb["body_toks"][: 6 * n_vars]
    assert pa["body_toks"][-12:] == pb["body_toks"][-12:]
    assert pa["env"] != pb["env"]
    return pa, pb


def make_batch(
    rng: np.random.Generator,
    batch_size: int,
    *,
    var_pool: list[tuple[str, str]],
    val_pool: list[tuple[str, str]],
    n_vars: int,
    op_min: int,
    op_max: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs: list[list[int]] = []
    q_masks: list[list[bool]] = []
    for _ in range(batch_size):
        n_ops = int(rng.integers(op_min, op_max + 1))
        prog = sample_compositional_program(rng, var_pool, val_pool, n_vars=n_vars, n_ops=n_ops)
        toks = list(prog["body_toks"])
        qm = [False] * len(toks)
        for v in prog["q_order"]:
            q_toks = encode_query_tokens(v, prog["env"][v])
            ans_m = [False, False, False, False, False, True, False, False, False]
            toks.extend(q_toks)
            qm.extend(ans_m)
        seqs.append(toks)
        q_masks.append(qm)
    max_len = max(len(s) for s in seqs)
    x = torch.zeros((batch_size, max_len), dtype=torch.long)
    pad_m = torch.zeros((batch_size, max_len), dtype=torch.bool)
    ans_pos = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, (s, qm) in enumerate(zip(seqs, q_masks)):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        pad_m[i, : len(s)] = True
        ans_pos[i, : len(qm)] = torch.tensor(qm, dtype=torch.bool)
    return x.to(device), pad_m.to(device), ans_pos.to(device)


class CausalConvBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 9):
        super().__init__()
        self.k = kernel_size
        self.ln1 = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(self.ln1(x).transpose(1, 2), (self.k - 1, 0))
        h = self.dw(h).transpose(1, 2)
        u, g = self.pw1(h).chunk(2, dim=-1)
        x = x + self.pw2(u * F.silu(g))
        x = x + self.mlp(self.ln2(x))
        return x


class ControlledOrthonormalLM(nn.Module):
    def __init__(self, variant: str, d_model: int = 128, win: int = 12):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.win = win
        self.dk = 128
        self.dv = 128
        bl, br = build_kron_bank(seed=0)
        self.register_buffer("bank_left", bl)
        self.register_buffer("bank_right", br)
        val_mat = torch.zeros(64, 128)
        for i, h in enumerate(DIGITS_HI):
            for j, l in enumerate(DIGITS_LO):
                val_mat[i * 8 + j] = torch.outer(bl[TOK2ID[h]], br[TOK2ID[f"lo_{l}"]]).reshape(128)
        self.register_buffer("val_codebook", val_mat)

        self.emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pre1 = CausalConvBlock(d_model, kernel_size=9)
        self.pre2 = CausalConvBlock(d_model, kernel_size=9)
        self.ln_mem = nn.LayerNorm(d_model)
        self.ptr_dim = 32
        self.ptr_q = nn.Linear(d_model, 4 * self.ptr_dim, bias=False)
        self.ptr_k = nn.Linear(d_model, 4 * self.ptr_dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(4, win))

        if variant == "deltanet_set":
            n_g = 1
        elif variant == "deltanet_set_copy":
            n_g = 2
        elif variant == "signed_deltanet":
            n_g = 2
            self.refl_coef = nn.Linear(d_model, 2)
            nn.init.zeros_(self.refl_coef.weight)
            with torch.no_grad():
                self.refl_coef.bias.copy_(torch.tensor([1.0, -1.0]))
        elif variant == "deltaproduct_2step":
            n_g = 3
            self.dp_coef = nn.Linear(d_model, 4)
            nn.init.zeros_(self.dp_coef.weight)
            with torch.no_grad():
                self.dp_coef.bias.copy_(torch.tensor([1.0, 0.0, 1.0, -1.0]))
        elif variant == "spin_deltaswap":
            n_g = 3
        else:
            raise ValueError(variant)

        self.gate_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_g))
        nn.init.normal_(self.gate_head[-1].weight, std=0.02)
        with torch.no_grad():
            self.gate_head[-1].bias.fill_(-0.45)
        self.read_scale = nn.Parameter(torch.tensor(12.0))
        self.ntp_head = nn.Linear(d_model + self.dv, VOCAB_SIZE, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        temp_ptr: float = 1.0,
        temp_gate: float = 1.0,
        ptr_mode: str = "soft",
        gate_mode: str = "soft",
        ablate_routing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        B, L = tokens.shape
        x = self.pre2(self.pre1(self.emb(tokens)))
        if ablate_routing:
            mem = torch.zeros((B, L, self.dv), device=tokens.device, dtype=x.dtype)
            val_logits = self.read_scale * torch.matmul(mem.float(), self.val_codebook.T)
            ntp_logits = self.ntp_head(torch.cat([x, mem], dim=-1))
            return val_logits, ntp_logits, {"frac_gate_rate": 0.0, "idle_rate": 1.0}

        h = self.ln_mem(x)
        kp = kron_pair_vecs(tokens, self.bank_left, self.bank_right)
        W = self.win
        pq = self.ptr_q(h).view(B, L, 4, self.ptr_dim)
        pk = self.ptr_k(h).view(B, L, 4, self.ptr_dim)
        pk_pad = F.pad(pk, (0, 0, 0, 0, W - 1, 0))
        kp_pad = F.pad(kp, (0, 0, W - 1, 0))
        pk_win = pk_pad.unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        kp_win = kp_pad.unfold(1, W, 1).permute(0, 1, 3, 2)
        scores = torch.einsum("blhd,blwhd->blhw", pq, pk_win) / math.sqrt(self.ptr_dim)
        scores = scores + self.rel_bias[None, None, :, :]
        pos_idx = torch.arange(L, device=tokens.device)[:, None]
        off_idx = torch.arange(W - 1, -1, -1, device=tokens.device)[None, :]
        valid_win = (pos_idx - off_idx) >= 0
        scores = scores.masked_fill(~valid_win[None, :, None, :], -1e4)
        probs = F.softmax(scores / max(temp_ptr, 0.12), dim=-1)
        pos_win = scores.argmax(dim=-1)
        valid_k = (kp_win.norm(dim=-1) > 0.5).to(probs.dtype)
        sim = (torch.einsum("blwd,blud->blwu", kp_win, kp_win) > 0.95).to(probs.dtype)
        sim = sim * valid_k.unsqueeze(-1) * valid_k.unsqueeze(-2)
        eye_w = torch.eye(W, device=tokens.device, dtype=probs.dtype)[None, None, :, :]
        sim = torch.maximum(sim, eye_w * (1.0 - valid_k).unsqueeze(-1) * (1.0 - valid_k).unsqueeze(-2))
        agg = torch.einsum("blhw,blwu->blhu", probs, sim)
        agg_win = agg.argmax(dim=-1)
        pos_vec = kp_win.gather(2, pos_win.unsqueeze(-1).expand(-1, -1, -1, self.dk))
        agg_vec = kp_win.gather(2, agg_win.unsqueeze(-1).expand(-1, -1, -1, self.dk))
        disagree_rate = float(((pos_vec - agg_vec).norm(dim=-1) > 0.1).float().mean().item())
        if ptr_mode == "pos_hard":
            alpha = F.one_hot(pos_win, num_classes=W).to(scores.dtype)
        elif ptr_mode == "addr_agg_hard":
            alpha = F.one_hot(agg_win, num_classes=W).to(scores.dtype)
        else:
            alpha = probs
        vecs = torch.einsum("blhw,blwd->blhd", alpha, kp_win)
        vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k1, k2, qk, vk = vecs.unbind(2)

        gl = self.gate_head(h)
        soft_gates = torch.clamp(0.5 + gl / max(2.0 * temp_gate, 0.16), 0.0, 1.0)
        soft_gf = soft_gates.float()
        soft_frac_rate = float(((soft_gf > 1e-4) & (soft_gf < 1.0 - 1e-4)).float().mean().item())
        if gate_mode == "hard":
            gates = (gl > 0.0).to(gl.dtype)
        else:
            gates = soft_gates
        gf = gates.float()
        frac_rate = float(((gf > 1e-4) & (gf < 1.0 - 1e-4)).float().mean().item())
        idle_rate = float((gf.max(dim=-1).values < 1e-4).float().mean().item())
        impulse_reg = torch.sqrt(gf + 1e-6).sum(dim=-1).mean()
        zeros = torch.zeros_like(gates[..., 0])

        if self.variant == "deltanet_set":
            mem = spindeltaswap_scan(
                qk.unsqueeze(1), k1.unsqueeze(1), k2.unsqueeze(1), vk.unsqueeze(1),
                gates[..., 0].unsqueeze(1), zeros.unsqueeze(1), zeros.unsqueeze(1),
            ).squeeze(1)
        elif self.variant == "deltanet_set_copy":
            mem = spindeltaswap_scan(
                qk.unsqueeze(1), k1.unsqueeze(1), k2.unsqueeze(1), vk.unsqueeze(1),
                gates[..., 0].unsqueeze(1), gates[..., 1].unsqueeze(1), zeros.unsqueeze(1),
            ).squeeze(1)
        elif self.variant == "spin_deltaswap":
            fg, sg = gates[..., 1], gates[..., 2]
            mem = spindeltaswap_scan(
                qk.unsqueeze(1), k1.unsqueeze(1), k2.unsqueeze(1), vk.unsqueeze(1),
                gates[..., 0].unsqueeze(1), (fg * (1.0 - sg)).unsqueeze(1), (fg * sg).unsqueeze(1),
            ).squeeze(1)
        elif self.variant == "signed_deltanet":
            rc = self.refl_coef(h)
            raw_r = rc[..., 0:1] * k1 + rc[..., 1:2] * k2
            rn = raw_r.norm(dim=-1, keepdim=True)
            kr = raw_r / rn.clamp_min(1e-6)
            scale_r = (rn.squeeze(-1) / math.sqrt(2.0)).clamp(0.0, 1.0)
            q_dbl = torch.stack([qk, qk], dim=2).reshape(B, 2 * L, self.dk)
            k_dbl = torch.stack([k1, kr], dim=2).reshape(B, 2 * L, self.dk)
            v_dbl = torch.stack([vk, torch.zeros_like(vk)], dim=2).reshape(B, 2 * L, self.dv)
            b_dbl = torch.stack([gates[..., 0], 2.0 * gates[..., 1] * scale_r], dim=2).reshape(B, 2 * L)
            z_dbl = torch.zeros_like(b_dbl)
            mem = spindeltaswap_scan(
                q_dbl.unsqueeze(1), k_dbl.unsqueeze(1), k_dbl.unsqueeze(1), v_dbl.unsqueeze(1),
                b_dbl.unsqueeze(1), z_dbl.unsqueeze(1), z_dbl.unsqueeze(1),
            ).squeeze(1)[:, 0::2, :]
        elif self.variant == "deltaproduct_2step":
            dc = self.dp_coef(h)
            raw_1 = dc[..., 0:1] * k1 + dc[..., 1:2] * k2
            raw_2 = dc[..., 2:3] * k1 + dc[..., 3:4] * k2
            n1 = raw_1.norm(dim=-1, keepdim=True)
            n2 = raw_2.norm(dim=-1, keepdim=True)
            ka = raw_1 / n1.clamp_min(1e-6)
            kb = raw_2 / n2.clamp_min(1e-6)
            sb = (n2.squeeze(-1) / math.sqrt(2.0)).clamp(0.0, 1.0)
            q_dbl = torch.stack([qk, qk], dim=2).reshape(B, 2 * L, self.dk)
            k_dbl = torch.stack([ka, kb], dim=2).reshape(B, 2 * L, self.dk)
            k2_dbl = torch.stack([k2, k1], dim=2).reshape(B, 2 * L, self.dk)
            v_dbl = torch.stack([vk, torch.zeros_like(vk)], dim=2).reshape(B, 2 * L, self.dv)
            b_dbl = torch.stack([gates[..., 0], 2.0 * gates[..., 1] * sb], dim=2).reshape(B, 2 * L)
            c_dbl = torch.stack([gates[..., 2], zeros], dim=2).reshape(B, 2 * L)
            z_dbl = torch.zeros_like(b_dbl)
            mem = spindeltaswap_scan(
                q_dbl.unsqueeze(1), k_dbl.unsqueeze(1), k2_dbl.unsqueeze(1), v_dbl.unsqueeze(1),
                b_dbl.unsqueeze(1), c_dbl.unsqueeze(1), z_dbl.unsqueeze(1),
            ).squeeze(1)[:, 0::2, :]

        val_logits = self.read_scale * torch.matmul(mem.float(), self.val_codebook.T)
        ntp_logits = self.ntp_head(torch.cat([x, mem], dim=-1))
        return val_logits, ntp_logits, {
            "soft_frac_gate_rate": soft_frac_rate,
            "post_frac_gate_rate": frac_rate,
            "frac_gate_rate": frac_rate,
            "idle_rate": idle_rate,
            "addr_vs_pos_disagreement_rate": disagree_rate,
            "impulse_reg": impulse_reg,
        }


@torch.no_grad()
def eval_suite_independent(
    model: ControlledOrthonormalLM,
    programs: list[dict[str, Any]],
    device: torch.device,
    *,
    ptr_mode: str = "soft",
    gate_mode: str = "soft",
    ablate_routing: bool = False,
) -> dict[str, Any]:
    model.eval()
    all_ok = 0
    single_ok = 0
    total_q = 0
    fracs: list[float] = []
    soft_fracs: list[float] = []
    idles: list[float] = []
    disagrees: list[float] = []
    for prog in programs:
        body = prog["body_toks"]
        prog_ok = True
        seqs = [body + encode_query_tokens(v) for v in prog["q_order"]]
        xt = torch.tensor(seqs, dtype=torch.long, device=device)
        v_lg, _, st = model(xt, temp_ptr=0.12, temp_gate=0.10, ptr_mode=ptr_mode, gate_mode=gate_mode, ablate_routing=ablate_routing)
        fracs.append(st["frac_gate_rate"])
        soft_fracs.append(st.get("soft_frac_gate_rate", st["frac_gate_rate"]))
        idles.append(st["idle_rate"])
        disagrees.append(st.get("addr_vs_pos_disagreement_rate", 0.0))
        preds = v_lg[:, -1].argmax(dim=-1).tolist()
        for pred, v in zip(preds, prog["q_order"]):
            ok = pred == val_to_idx(prog["env"][v])
            single_ok += int(ok)
            total_q += 1
            if not ok:
                prog_ok = False
        all_ok += int(prog_ok)
    n = max(len(programs), 1)
    return {
        "n_programs": len(programs),
        "all_queries_exact": round(all_ok / n, 4),
        "single_query_exact": round(single_ok / max(total_q, 1), 4),
        "mean_soft_frac_gate_rate": round(float(np.mean(soft_fracs)), 5) if soft_fracs else 0.0,
        "mean_post_frac_gate_rate": round(float(np.mean(fracs)), 5) if fracs else 0.0,
        "mean_idle_rate": round(float(np.mean(idles)), 4) if idles else 0.0,
        "mean_addr_vs_pos_disagreement": round(float(np.mean(disagrees)), 5) if disagrees else 0.0,
    }


@torch.no_grad()
def eval_twins_independent(
    model: ControlledOrthonormalLM,
    twins: list[tuple[dict[str, Any], dict[str, Any]]],
    device: torch.device,
    *,
    ptr_mode: str = "soft",
    gate_mode: str = "soft",
    ablate_routing: bool = False,
) -> dict[str, float]:
    both_ok = 0
    for pa, pb in twins:
        ra = eval_suite_independent(model, [pa], device, ptr_mode=ptr_mode, gate_mode=gate_mode, ablate_routing=ablate_routing)
        rb = eval_suite_independent(model, [pb], device, ptr_mode=ptr_mode, gate_mode=gate_mode, ablate_routing=ablate_routing)
        both_ok += int(ra["all_queries_exact"] == 1.0 and rb["all_queries_exact"] == 1.0)
    return {"n_twins": len(twins), "both_allN_exact": round(both_ok / max(len(twins), 1), 4)}


def build_suites(seed: int, n_progs: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "unseen_N4_L12": [sample_compositional_program(rng, TEST_VARS, TEST_VALS, n_vars=4, n_ops=12, require_non_trivial=True, verify_exec=(i < 4)) for i in range(n_progs)],
        "unseen_N4_L64": [sample_compositional_program(rng, TEST_VARS, TEST_VALS, n_vars=4, n_ops=64, require_non_trivial=True, verify_exec=(i < 4)) for i in range(n_progs)],
        "unseen_N8_L128": [sample_compositional_program(rng, TEST_VARS, TEST_VALS, n_vars=8, n_ops=128, require_non_trivial=True, verify_exec=(i < 2)) for i in range(n_progs)],
        "unseen_N12_L256": [sample_compositional_program(rng, TEST_VARS, TEST_VALS, n_vars=12, n_ops=256, require_non_trivial=True, verify_exec=(i < 2)) for i in range(n_progs)],
        "a21_mid_t65_L128": [sample_a21_unseen_twin(rng, TEST_VARS, TEST_VALS, n_vars=6, n_ops=128, pos_mode="mid", verify_exec=(i < 2)) for i in range(n_progs)],
        "a21_early_t1_L128": [sample_a21_unseen_twin(rng, TEST_VARS, TEST_VALS, n_vars=6, n_ops=128, pos_mode="early", verify_exec=(i < 2)) for i in range(n_progs)],
        "a21_uniform_L128": [sample_a21_unseen_twin(rng, TEST_VARS, TEST_VALS, n_vars=6, n_ops=128, pos_mode="uniform", verify_exec=(i < 2)) for i in range(n_progs)],
    }


DISCRETIZATION_MODES = [
    ("soft_soft", "soft", "soft"),
    ("soft_hard", "soft", "hard"),
    ("pos_hard_soft", "pos_hard", "soft"),
    ("pos_hard_hard", "pos_hard", "hard"),
    ("addr_agg_hard_hard", "addr_agg_hard", "hard"),
]


def train_one(
    variant: str,
    loss_mode: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_suites: dict[str, Any],
    sealed_suites: dict[str, Any],
    save_dir: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 777)
    model = ControlledOrthonormalLM(variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.time()
    last_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        frac = step / max(steps, 1)
        temp_ptr = max(0.12, 1.0 * (0.12 ** (frac / 0.75)))
        temp_gate = max(0.10, 1.0 * (0.10 ** (frac / 0.75)))
        x, pad_m, ans_pos = make_batch(rng, batch_size, var_pool=TRAIN_VARS, val_pool=TRAIN_VALS, n_vars=4, op_min=2, op_max=8, device=device)
        v_lg, ntp_lg, st = model(x, temp_ptr=temp_ptr, temp_gate=temp_gate)

        hi_toks = x[:, 1:]
        lo_toks = F.pad(x[:, 2:], (0, 1), value=0)
        hi_idx = hi_toks - TOK2ID[DIGITS_HI[0]]
        lo_idx = lo_toks - TOK2ID[f"lo_{DIGITS_LO[0]}"]
        val_tgt = (hi_idx * 8 + lo_idx).clamp(0, 63)
        ans_mask = ans_pos[:, :-1]
        loss_ans = F.cross_entropy(v_lg[:, :-1][ans_mask], val_tgt[ans_mask])
        loss_imp = 0.025 * st["impulse_reg"]
        if loss_mode == "answer_only":
            loss = loss_ans + loss_imp
        else:
            ntp_tgt = x[:, 1:].clone()
            ntp_tgt[~pad_m[:, 1:]] = -100
            loss_ntp = F.cross_entropy(ntp_lg[:, :-1].reshape(-1, VOCAB_SIZE), ntp_tgt.reshape(-1), ignore_index=-100)
            loss = loss_ans + 0.25 * loss_ntp + loss_imp

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
        if step % max(steps // 5, 1) == 0 or step == steps:
            v12 = eval_suite_independent(model, val_suites["unseen_N4_L12"][:8], device, ptr_mode="addr_agg_hard", gate_mode="hard")
            v64 = eval_suite_independent(model, val_suites["unseen_N4_L64"][:8], device, ptr_mode="addr_agg_hard", gate_mode="hard")
            print(
                f"[{variant}|{loss_mode}|s={seed}] step={step}/{steps} loss={last_loss:.4f} "
                f"val_u12_agg={v12['all_queries_exact']:.3f} val_u64_agg={v64['all_queries_exact']:.3f} "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )

    ckpt_path = ""
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        cp = save_dir / f"{variant}_{loss_mode}_s{seed}.pt"
        torch.save({"variant": variant, "loss_mode": loss_mode, "seed": seed, "state_dict": model.state_dict()}, cp)
        ckpt_path = str(cp)

    rec: dict[str, Any] = {
        "variant": variant,
        "loss_mode": loss_mode,
        "seed": seed,
        "n_params": n_params,
        "train_sec": round(time.time() - t0, 2),
        "final_loss": round(last_loss, 5),
        "ckpt_path": ckpt_path,
        "sealed": {},
    }
    for name, data in sealed_suites.items():
        is_twin = name.startswith("a21_")
        rec["sealed"][name] = {}
        for mname, pm, gm in DISCRETIZATION_MODES:
            if is_twin:
                rec["sealed"][name][mname] = eval_twins_independent(model, data, device, ptr_mode=pm, gate_mode=gm)
            else:
                rec["sealed"][name][mname] = eval_suite_independent(model, data, device, ptr_mode=pm, gate_mode=gm)
        if name in ("unseen_N4_L64", "a21_mid_t65_L128"):
            rec["sealed"][name]["ablated"] = (
                eval_twins_independent(model, data, device, ablate_routing=True)
                if is_twin
                else eval_suite_independent(model, data, device, ablate_routing=True)
            )
    return rec


def run_verify() -> None:
    bl, br = build_kron_bank(seed=0)
    var_vecs = torch.stack([torch.outer(bl[TOK2ID[p]], br[TOK2ID[s]]).reshape(128) for p, s in ALL_VARS])
    val_vecs = torch.stack([torch.outer(bl[TOK2ID[h]], br[TOK2ID[f"lo_{l}"]]).reshape(128) for h, l in ALL_VALS])
    all_vecs = torch.cat([var_vecs, val_vecs], dim=0)
    gram = all_vecs @ all_vecs.T
    err = float((gram - torch.eye(128)).abs().max().item())
    assert err < 1e-5, f"Kron bank not orthonormal: {err}"

    toy_k = torch.stack([var_vecs[0], var_vecs[0], var_vecs[1]], dim=0)[None, None]
    toy_p = torch.tensor([[[[0.30, 0.30, 0.40]]]])
    toy_sim = (torch.einsum("blwd,blud->blwu", toy_k, toy_k) > 0.95).float()
    toy_agg = torch.einsum("blhw,blwu->blhu", toy_p, toy_sim)
    assert int(toy_p.argmax(dim=-1).item()) == 2 and int(toy_agg.argmax(dim=-1).item()) in (0, 1)

    rng = np.random.default_rng(7)
    device = torch.device("cpu")
    suites = build_suites(20261225, n_progs=4)
    for var in ("deltanet_set", "deltanet_set_copy", "signed_deltanet", "deltaproduct_2step", "spin_deltaswap"):
        m = ControlledOrthonormalLM(var).to(device)
        m.train()
        x, pm, ap = make_batch(rng, 2, var_pool=TRAIN_VARS, val_pool=TRAIN_VALS, n_vars=4, op_min=2, op_max=4, device=device)
        v_lg, ntp_lg, st = m(x, temp_ptr=1.0, temp_gate=1.0)
        assert st["frac_gate_rate"] > 0.0
        hi_idx = x[:, 1:] - TOK2ID[DIGITS_HI[0]]
        lo_idx = F.pad(x[:, 2:], (0, 1), value=0) - TOK2ID[f"lo_{DIGITS_LO[0]}"]
        vt = (hi_idx * 8 + lo_idx).clamp(0, 63)
        loss = F.cross_entropy(v_lg[:, :-1][ap[:, :-1]], vt[ap[:, :-1]]) + 0.1 * F.cross_entropy(ntp_lg[:, :-1].reshape(-1, VOCAB_SIZE), x[:, 1:].reshape(-1))
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)]
        assert not dead, f"{var} dead grads: {dead}"
        print(f"R2_ORTH_VERIFY_OK variant={var} params={sum(p.numel() for p in m.parameters())} soft_frac_g={st['frac_gate_rate']:.3f}", flush=True)
    print(f"ROUND2_ORTH_VERIFY_PASS kron_orth_err={err:.2e} suites={list(suites.keys())}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "run"], default="verify")
    ap.add_argument("--variants", type=str, default="spin_deltaswap,signed_deltanet,deltaproduct_2step,deltanet_set_copy,deltanet_set")
    ap.add_argument("--loss-modes", type=str, default="answer_only")
    ap.add_argument("--seeds", type=str, default="17,29,43")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--eval-n", type=int, default=24)
    ap.add_argument("--save-dir", type=str, default="")
    ap.add_argument("--out", type=str, default="out_round2_orthonormal_5arm.json")
    args = ap.parse_args()

    if args.mode == "verify":
        run_verify()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_suites = build_suites(20261225, n_progs=12)
    sealed_suites = build_suites(88881225, n_progs=args.eval_n)
    save_dir = Path(args.save_dir) if args.save_dir else None

    records = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for lm in [s.strip() for s in args.loss_modes.split(",") if s.strip()]:
        for var in [s.strip() for s in args.variants.split(",") if s.strip()]:
            for seed in [int(s.strip()) for s in args.seeds.split(",") if s.strip()]:
                rec = train_one(var, lm, seed, args.steps, args.batch_size, args.lr, device, val_suites, sealed_suites, save_dir=save_dir)
                records.append(rec)
                out_path.write_text(json.dumps({
                    "experiment": "round2_orthonormal_5arm_controlled_deltaswap",
                    "kron_dim": 128,
                    "n_train_vars": len(TRAIN_VARS),
                    "n_test_vars": len(TEST_VARS),
                    "n_train_vals": len(TRAIN_VALS),
                    "n_test_vals": len(TEST_VALS),
                    "records": records,
                }, indent=2))
    print(f"ROUND2_ORTH_DONE out={out_path} n_records={len(records)}", flush=True)


if __name__ == "__main__":
    main()
