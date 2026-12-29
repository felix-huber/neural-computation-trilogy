# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PLANES_ALL = ("M0_c", "M1_s0", "M1_c", "M2_s1", "M2_s0", "M2_c")
PLANES_SAVED = ("M1_s0", "M2_s1", "M2_s0")
ARMS = (
    "normal",
    "normal_chunked",
    "corrupt_saved_frames_only",
    "permute_occupied_payloads",
    "clear_every_16",
    "swap_S0_only",
)


def _entmax15(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z_s = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z_s, dim=dim, descending=True)
    d_sz = int(z.shape[dim])
    ks = torch.arange(1, d_sz + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.ndim
    shape[dim] = d_sz
    ks = ks.view(shape)
    mean_k = z_sorted.cumsum(dim=dim) / ks
    mean_sq_k = (z_sorted * z_sorted).cumsum(dim=dim) / ks
    ss_k = (ks * (mean_sq_k - mean_k * mean_k)).clamp_min(0.0)
    tau_k = mean_k - torch.sqrt((4.0 - ss_k).clamp_min(0.0) / ks)
    valid = (ss_k <= 4.0) & (z_sorted > tau_k)
    k_idx = (valid.sum(dim=dim, keepdim=True).clamp_min(1) - 1).to(torch.long)
    tau = tau_k.gather(dim, k_idx)
    s = ((z_s - tau) * 0.5).clamp_min(0.0)
    return s * s


def _entmax15_binary_gate(z: torch.Tensor) -> torch.Tensor:
    return _entmax15(torch.stack((torch.zeros_like(z), z), dim=-1), dim=-1)[..., 1]


def _hash_rademacher_basis(ids: torch.Tensor, d_key: int, dtype: torch.dtype) -> torch.Tensor:
    mask31 = 0x7FFFFFFF
    dims = torch.arange(int(d_key), device=ids.device, dtype=torch.int64)
    h = ((((ids.to(torch.int64) & mask31).unsqueeze(-1) * 1103515245) + 12345) ^ ((dims + 1) * 1597334677)) & mask31
    h = ((h ^ (h >> 15)) * 668265263) & mask31
    h = ((h ^ (h >> 13)) * 374761393) & mask31
    h = h ^ (h >> 16)
    return (((h >> 7) & 1).to(torch.float32) * 2.0 - 1.0).to(dtype)


def _rope_cos_sin(t: int, hd: int, pos_offset: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos = torch.arange(pos_offset, pos_offset + t, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv_freq[None, :]
    return ang.cos().to(dtype)[None, None, :, :], ang.sin().to(dtype)[None, None, :, :]


class CausalSWABlock(nn.Module):
    def __init__(self, d: int, nh: int, w: int) -> None:
        super().__init__()
        self.nh = int(nh)
        self.hd = int(d // nh)
        self.w = int(w)
        dff = ((d * 8) // 3 + 31) // 32 * 32
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        *,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        q_lin, k_lin, v_lin = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        k = k_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        v = v_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        q_rot = torch.stack((q[..., ::2] * c - q[..., 1::2] * s, q[..., ::2] * s + q[..., 1::2] * c), dim=-1).flatten(-2)
        k_rot = torch.stack((k[..., ::2] * c - k[..., 1::2] * s, k[..., ::2] * s + k[..., 1::2] * c), dim=-1).flatten(-2)
        if state is not None:
            k_full = torch.cat((state[0], k_rot), dim=2)
            v_full = torch.cat((state[1], v), dim=2)
            past_len = int(state[0].shape[2])
        else:
            k_full, v_full, past_len = k_rot, v, 0
        q_pos = torch.arange(past_len, past_len + t, device=x.device).unsqueeze(1)
        k_pos = torch.arange(0, past_len + t, device=x.device).unsqueeze(0)
        diff = q_pos - k_pos
        allow = (diff >= 0) & (diff < self.w)
        mask = torch.zeros((1, 1, t, past_len + t), device=x.device, dtype=q_rot.dtype)
        mask.masked_fill_(~allow.view(1, 1, t, past_len + t), float("-inf"))
        attn_out = F.scaled_dot_product_attention(q_rot, k_full, v_full, attn_mask=mask)
        keep = self.w - 1
        next_state = (k_full[:, :, -keep:].detach(), v_full[:, :, -keep:].detach())
        x = x + self.o(attn_out.transpose(1, 2).contiguous().view(b, t, d))
        a, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g), next_state


class SixPlaneSavepointRAM(nn.Module):
    def __init__(self, d: int = 64, n_buckets: int = 64, d_key: int = 64, d_tag: int = 32, dm: int = 32) -> None:
        super().__init__()
        self.d = int(d)
        self.n_heads = 2
        self.n_sets = int(n_buckets)
        self.d_key = int(d_key)
        self.d_tag = int(d_tag)
        self.dm = int(dm)
        self.read_scale = math.sqrt(float(d) / float(dm))
        self.wg_cm_p1 = 32749
        self.wg_cm_p2 = 32719
        self.sp_cm_p1 = 32749
        self.sp_cm_p2 = 32719

        self.register_buffer("codebook", torch.zeros((2, n_buckets, d_key)))
        self.register_buffer("write_lag_idx", torch.tensor([0, 1], dtype=torch.long))
        self.register_buffer("sp_head_mask", torch.tensor([0.0, 1.0]).view(1, 2, 1, 1))
        self.register_buffer("sp_op_scale", torch.full((3,), 14.0))
        self.register_buffer("sp_z_base", torch.full((3,), -1.25))
        self.register_buffer("wg_cm_scale", torch.full((1,), 14.0))
        self.register_buffer("wg_cm_z_base", torch.full((1,), -1.25))

        self.hn = nn.RMSNorm(d)
        self.en = nn.RMSNorm(d)
        self.wg = nn.Linear(d, 2)
        self.wg_cm1 = nn.Embedding(self.wg_cm_p1, 1)
        self.wg_cm2 = nn.Embedding(self.wg_cm_p2, 1)
        self.tap_r = nn.Linear(d, 8)
        self.tap_r_tx2_out = nn.Linear(3 * d, 4)
        self.sp_bi1 = nn.Embedding(self.sp_cm_p1, 3)
        self.sp_bi2 = nn.Embedding(self.sp_cm_p2, 3)
        self.sp_auth_w = nn.Parameter(torch.zeros(d))
        self.sp_auth_b = nn.Parameter(torch.zeros(1))
        self.vp = nn.Linear(d, 2 * dm, bias=False)
        self.op = nn.Linear(2 * dm, d, bias=False)
        self.head_gain = nn.Parameter(torch.zeros(2))
        self.ram_alpha = nn.Parameter(torch.zeros(()))
        self.ram_alpha_cache = nn.Parameter(torch.zeros(()))

    def _project_out_lag(self, hn: torch.Tensor, en_x: torch.Tensor, lag: int, xe_hist: torch.Tensor | None) -> torch.Tensor:
        bsz, seq_len, dim = en_x.shape
        if xe_hist is None:
            pad = torch.zeros((bsz, 4, dim), device=en_x.device, dtype=en_x.dtype)
        elif int(xe_hist.shape[1]) < 4:
            pad = torch.cat((torch.zeros((bsz, 4 - int(xe_hist.shape[1]), dim), device=en_x.device, dtype=en_x.dtype), xe_hist.to(en_x.device, en_x.dtype)), dim=1)
        else:
            pad = xe_hist[:, -4:, :].to(en_x.device, en_x.dtype)
        full = torch.cat((pad, en_x), dim=1)
        x_lag = full[:, 4 - lag : 4 - lag + seq_len, :].float()
        x_norm = x_lag.norm(dim=-1, keepdim=True)
        u = torch.where(x_norm > 1e-6, x_lag / x_norm.clamp_min(1e-6), torch.zeros_like(x_lag))
        hn_f = hn.float()
        return (hn_f - (hn_f * u).sum(dim=-1, keepdim=True) * u).to(hn.dtype)

    def _compute_spp(self, ids: torch.Tensor, en_x: torch.Tensor, xe_hist: torch.Tensor | None, sp_prev_id: torch.Tensor | None, sp_prev_p: torch.Tensor | None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len = ids.shape
        dev = ids.device
        ids_i64 = ids.to(torch.int64)
        if sp_prev_id is None:
            id_pad = torch.full((bsz, 2), -1, device=dev, dtype=torch.int64)
        elif int(sp_prev_id.shape[1]) < 2:
            id_pad = torch.cat((torch.full((bsz, 2 - int(sp_prev_id.shape[1])), -1, device=dev, dtype=torch.int64), sp_prev_id.to(dev, torch.int64)), dim=1)
        else:
            id_pad = sp_prev_id[:, -2:].to(dev, torch.int64)
        full_ids = torch.cat((id_pad, ids_i64), dim=1)
        ids_prev2 = full_ids[:, :seq_len]
        ids_prev1 = full_ids[:, 1 : 1 + seq_len]
        has_prev2 = (ids_prev2 >= 0).unsqueeze(-1)
        h1 = (ids_prev2.clamp_min(0) * 16777619 + ids_prev1.clamp_min(0) * 1315423911 + ids_i64 * 2654435761) % self.sp_cm_p1
        h2 = (ids_prev2.clamp_min(0) * 2166136261 + ids_prev1.clamp_min(0) * 2246822519 + ids_i64 * 3266489917 + 17) % self.sp_cm_p2
        sc = self.sp_op_scale.to(dev, torch.float32).view(1, 1, 3)
        w1_pos = F.relu(self.sp_bi1.weight.float())
        w2_pos = F.relu(self.sp_bi2.weight.float())
        s1 = torch.linalg.vector_norm(w1_pos, ord=2, dim=0).clamp_min(0.10).view(1, 1, 3)
        s2 = torch.linalg.vector_norm(w2_pos, ord=2, dim=0).clamp_min(0.10).view(1, 1, 3)
        m1 = w1_pos.amax(dim=0)
        m2 = w2_pos.amax(dim=0)
        a0 = sc * (self.sp_bi1(h1).float() / s1)
        a1 = sc * (self.sp_bi2(h2).float() / s2)
        zb = self.sp_z_base.to(dev, torch.float32).view(1, 1, 3)
        op_live = (torch.minimum(m1, m2) >= 0.10).view(1, 1, 3)
        z_pair = -torch.logsumexp(torch.stack((-a0, -a1), dim=0), dim=0) + math.log(2.0) + 4.0 * zb
        z_pair = torch.where(has_prev2, z_pair, torch.full_like(z_pair, -20.0))

        rb_ready = self.ram_alpha.abs() >= 1.0
        s1_1d = s1.view(3)
        s2_1d = s2.view(3)
        push_c = torch.minimum(m1[0] / s1_1d[0], m2[0] / s2_1d[0])
        rb_c = torch.minimum(m1[1] / s1_1d[1], m2[1] / s2_1d[1])
        rel_ready = rb_ready & (push_c >= 0.50) & (rb_c >= 0.50) & (torch.minimum(m1[0], m2[0]) >= 0.10) & (torch.minimum(m1[1], m2[1]) >= 0.10)
        op_ready = torch.stack((rb_ready, rb_ready, rel_ready)).view(1, 1, 3)
        z_pair = torch.where(op_ready, z_pair, torch.full_like(z_pair, -20.0))

        g_pair = torch.where(op_live, _entmax15_binary_gate(z_pair), torch.sigmoid(z_pair))
        g_pair = torch.where(op_ready & has_prev2, g_pair, torch.zeros_like(g_pair))

        if xe_hist is None:
            pad_e = torch.zeros((bsz, 4, self.d), device=dev, dtype=torch.float32)
        elif int(xe_hist.shape[1]) < 4:
            pad_e = torch.cat((torch.zeros((bsz, 4 - int(xe_hist.shape[1]), self.d), device=dev, dtype=torch.float32), xe_hist.to(dev, torch.float32)), dim=1)
        else:
            pad_e = xe_hist[:, -4:, :].to(dev, torch.float32)
        en_u = F.normalize(torch.cat((pad_e, en_x.float()), dim=1), dim=-1, eps=1e-6)
        w_a = self.sp_auth_w.float()
        w_a = w_a / w_a.norm().clamp_min(1e-3)
        v_tok = 10.0 * (en_u * w_a.view(1, 1, self.d)).sum(dim=-1)
        v_win = torch.stack((v_tok[:, 3 : 3 + seq_len], v_tok[:, 2 : 2 + seq_len], v_tok[:, 1 : 1 + seq_len], v_tok[:, 0 : seq_len]), dim=-1)
        veto_max = torch.logsumexp(v_win, dim=-1, keepdim=True) - math.log(4.0)
        raw_auth = (self.sp_auth_b.float().clamp(-2.0, 4.0).view(1, 1, 1) + 0.5) - veto_max
        g_ctx = _entmax15_binary_gate(raw_auth)
        w_auth = ((g_pair - 0.05) / 0.15).clamp(0.0, 1.0)
        p_raw = g_pair * (1.0 - w_auth * (1.0 - g_ctx))

        if sp_prev_p is None:
            p_prev2_pad = torch.zeros((bsz, 2, 3), device=dev, dtype=torch.float32)
        elif int(sp_prev_p.shape[1]) < 2:
            p_prev2_pad = torch.cat((torch.zeros((bsz, 2 - int(sp_prev_p.shape[1]), 3), device=dev, dtype=torch.float32), sp_prev_p.to(dev, torch.float32)), dim=1)
        else:
            p_prev2_pad = sp_prev_p[:, -2:, :].to(dev, torch.float32)
        p_raw_full = torch.cat((p_prev2_pad, p_raw), dim=1)
        p_raw_prev1 = p_raw_full[:, 1 : 1 + seq_len, :]
        p_raw_prev2 = p_raw_full[:, 0 : seq_len, :]
        p_eff_rb = p_raw[..., 1] * (1.0 - p_raw_prev1[..., 1] - p_raw_prev1[..., 2]).clamp_min(0.0)
        p_eff_rel = p_raw[..., 2] * (1.0 - p_raw_prev1[..., 2]).clamp_min(0.0)
        p_eff_push = p_raw[..., 0] * (1.0 - p_raw_prev1.sum(dim=-1) - p_raw_prev2[..., 0]).clamp_min(0.0)
        p_eff = torch.stack((p_eff_push, p_eff_rb, p_eff_rel), dim=-1)
        p_sum = p_eff.sum(dim=-1, keepdim=True)
        p_ops = p_eff / p_sum.clamp_min(1.0)
        p_hold = (1.0 - p_sum).clamp_min(0.0)
        return torch.cat((p_hold, p_ops), dim=-1), (full_ids[:, -2:].detach().clone(), p_raw_full[:, -2:, :].detach().clone())

    def forward(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        ids: torch.Tensor,
        *,
        key_hist: torch.Tensor | None = None,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, _ = h.shape
        dev = h.device
        k_src = _hash_rademacher_basis(ids, self.d_key, x_emb.dtype)
        hn = self.hn(h)
        en_x = self.en(x_emb).float()
        xe_hist_in = None if state is None else state.get("_xe_hist")
        if xe_hist_in is None:
            xe_pad = torch.zeros((bsz, 5, self.d), device=dev, dtype=torch.float32)
        elif int(xe_hist_in.shape[1]) < 5:
            xe_pad = torch.cat((torch.zeros((bsz, 5 - int(xe_hist_in.shape[1]), self.d), device=dev, dtype=torch.float32), xe_hist_in.to(dev, torch.float32)), dim=1)
        else:
            xe_pad = xe_hist_in[:, -5:, :].to(dev, torch.float32)
        xe_full = torch.cat((xe_pad, en_x), dim=1)
        next_xe_hist = xe_full[:, -5:, :].detach().clone()

        scores = torch.einsum("btd,hmd->bthm", k_src.float(), self.codebook.float())
        b_cur = scores.argmax(dim=-1)
        b_pad = torch.zeros((bsz, 3, 2), device=dev, dtype=torch.long) if key_hist is None else key_hist.to(dev, torch.long)
        b_full = torch.cat((b_pad, b_cur), dim=1)
        b_lags = torch.stack((b_full[:, 2 : 2 + seq_len], b_full[:, 1 : 1 + seq_len], b_full[:, 0 : seq_len]), dim=-1)
        next_key_hist = b_full[:, -3:, :].detach().clone()
        b_write = torch.gather(b_lags, dim=-1, index=self.write_lag_idx.view(1, 1, 2, 1).expand(bsz, seq_len, 2, 1)).squeeze(-1)

        hn_w_tx = self._project_out_lag(hn, en_x, 2, xe_hist_in)
        tx_m = self.sp_head_mask.view(1, 1, 2) > 0.5
        wg_logits = torch.where(tx_m, self.wg(hn_w_tx).float(), self.wg(hn).float())
        beta = _entmax15_binary_gate(wg_logits)

        wg_prev_in = None if state is None else state.get("_wg_prev_id")
        if wg_prev_in is None:
            wg_pad = torch.full((bsz, 3), -1, device=dev, dtype=torch.int64)
        elif int(wg_prev_in.shape[1]) < 3:
            wg_pad = torch.cat((torch.full((bsz, 3 - int(wg_prev_in.shape[1])), -1, device=dev, dtype=torch.int64), wg_prev_in.to(dev, torch.int64)), dim=1)
        else:
            wg_pad = wg_prev_in[:, -3:].to(dev, torch.int64)
        wg_full_ids = torch.cat((wg_pad, ids.to(torch.int64)), dim=1)
        next_wg_prev_id = wg_full_ids[:, -3:].detach().clone()
        t3_w = wg_full_ids[:, :seq_len]
        t1_w = wg_full_ids[:, 2 : 2 + seq_len]
        has_prev3 = (t3_w >= 0).unsqueeze(-1)
        wh1 = (t3_w.clamp_min(0) * 1315423911 + t1_w.clamp_min(0) * 2654435761) % self.wg_cm_p1
        wh2 = (t3_w.clamp_min(0) * 2246822519 + t1_w.clamp_min(0) * 3266489917 + 17) % self.wg_cm_p2
        ww1_pos = F.relu(self.wg_cm1.weight.float())
        ww2_pos = F.relu(self.wg_cm2.weight.float())
        ws1 = torch.linalg.vector_norm(ww1_pos, ord=2, dim=0).clamp_min(0.10).view(1, 1, 1)
        ws2 = torch.linalg.vector_norm(ww2_pos, ord=2, dim=0).clamp_min(0.10).view(1, 1, 1)
        wsc = self.wg_cm_scale.float().view(1, 1, 1)
        wa0 = wsc * (self.wg_cm1(wh1).float() / ws1)
        wa1 = wsc * (self.wg_cm2(wh2).float() / ws2)
        z_w = -torch.logsumexp(torch.stack((-wa0, -wa1), dim=0), dim=0) + math.log(2.0) + 4.0 * self.wg_cm_z_base.float().view(1, 1, 1)
        z_w = torch.where(has_prev3, z_w, torch.full_like(z_w, -20.0))
        wg_live = (torch.minimum(ww1_pos.amax(dim=0), ww2_pos.amax(dim=0)) >= 0.10).view(1, 1, 1)
        g_w = torch.where(has_prev3, torch.where(wg_live, _entmax15_binary_gate(z_w), torch.sigmoid(z_w)), torch.zeros_like(z_w))

        en_u_w = F.normalize(xe_full.float(), dim=-1, eps=1e-6)
        w_a_w = self.sp_auth_w.float()
        w_a_w = w_a_w / w_a_w.norm().clamp_min(1e-3)
        v_tok_w = 10.0 * (en_u_w * w_a_w.view(1, 1, self.d)).sum(dim=-1)
        v_win_w = torch.stack((v_tok_w[:, 3 : 3 + seq_len], v_tok_w[:, 2 : 2 + seq_len], v_tok_w[:, 1 : 1 + seq_len], v_tok_w[:, 0 : seq_len]), dim=-1)
        veto_w = torch.logsumexp(v_win_w, dim=-1, keepdim=True) - math.log(4.0)
        raw_auth_w = (self.sp_auth_b.float().clamp(-2.0, 4.0).view(1, 1, 1) + 0.5) - veto_w
        g_ctx_w = _entmax15_binary_gate(raw_auth_w)
        w_auth_w = ((g_w - 0.05) / 0.15).clamp(0.0, 1.0)
        beta_l2 = g_w * (1.0 - w_auth_w * (1.0 - g_ctx_w))
        beta = torch.cat((beta[:, :, 0:1], beta_l2), dim=-1)

        hn_r_tx = self._project_out_lag(hn, en_x, 1, xe_hist_in)
        tr_logits = torch.where(tx_m.unsqueeze(-1), self.tap_r(hn_r_tx).float().view(bsz, seq_len, 2, 4), self.tap_r(hn).float().view(bsz, seq_len, 2, 4))
        win_r = F.normalize(torch.cat((xe_full[:, 5 : 5 + seq_len], xe_full[:, 3 : 3 + seq_len], xe_full[:, 1 : 1 + seq_len]), dim=-1).float(), dim=-1)
        tr_l2 = self.tap_r_tx2_out(win_r).float().view(bsz, seq_len, 1, 4)
        tr_logits = torch.cat((tr_logits[:, :, 0:1, :], tr_l2), dim=2)
        tr = _entmax15(tr_logits, dim=-1)[..., :3]

        v_in = self.vp(en_x).float().view(bsz, seq_len, 2, self.dm)
        spp, tok2_next = self._compute_spp(ids, en_x, xe_hist_in, None if state is None else state.get("_sp_prev_id"), None if state is None else state.get("_sp_prev_p"))

        kt_cur = F.normalize(k_src[..., : self.d_tag].float(), dim=-1)
        k_pad = torch.zeros((bsz, 3, self.d_tag), device=dev, dtype=torch.float32) if (state is None or "k_hist" not in state) else state["k_hist"].to(dev, torch.float32)
        k_full = torch.cat((k_pad, kt_cur), dim=1)
        k_lags = torch.stack((k_full[:, 2 : 2 + seq_len], k_full[:, 1 : 1 + seq_len], k_full[:, 0 : seq_len]), dim=2).unsqueeze(2).expand(bsz, seq_len, 2, 3, self.d_tag)
        next_k_hist = k_full[:, -3:, :].detach().clone()
        k_write = torch.gather(k_lags, dim=3, index=self.write_lag_idx.view(1, 1, 2, 1, 1).expand(bsz, seq_len, 2, 1, self.d_tag)).squeeze(3)

        if state is None:
            d0 = torch.ones((bsz, 1, 1, 1, 1), device=dev, dtype=torch.float32)
            d1 = torch.zeros_like(d0)
            d2 = torch.zeros_like(d0)
            m0_c = torch.zeros((bsz, 2, self.n_sets, self.d_tag, self.dm), device=dev, dtype=torch.float32)
            m1_s0, m1_c, m2_s1, m2_s0, m2_c = [torch.zeros_like(m0_c) for _ in range(5)]
        else:
            d0, d1, d2 = state["d0"].clone(), state["d1"].clone(), state["d2"].clone()
            m0_c, m1_s0, m1_c = state["M0_c"].clone(), state["M1_s0"].clone(), state["M1_c"].clone()
            m2_s1, m2_s0, m2_c = state["M2_s1"].clone(), state["M2_s0"].clone(), state["M2_c"].clone()

        tx_bool = self.sp_head_mask.view(1, 2, 1, 1, 1) > 0.5
        ones_h = torch.ones((bsz, 2, 1, 1, 1), device=dev, dtype=torch.float32)
        reads = []
        for ti in range(seq_len):
            m_exp = m0_c + m1_c + m2_c
            r_idx = b_lags[:, ti].view(bsz, 2, 3, 1, 1).expand(bsz, 2, 3, self.d_tag, self.dm)
            g = torch.gather(m_exp, dim=2, index=r_idx)
            r_lags = torch.einsum("bhld,bhldm->bhlm", k_lags[:, ti], g)
            reads.append((tr[:, ti].unsqueeze(-1) * r_lags).sum(dim=2))

            spt = spp[:, ti]
            ph = spt[:, 0].view(bsz, 1, 1, 1, 1)
            if float((1.0 - ph).abs().max().item()) > 0.0:
                pp = spt[:, 1].view(bsz, 1, 1, 1, 1)
                prb = spt[:, 2].view(bsz, 1, 1, 1, 1)
                prl = spt[:, 3].view(bsz, 1, 1, 1, 1)
                pop = prb + prl
                stay0 = ph + pop
                stay2 = ph + pp
                d0, d1, d2 = stay0 * d0 + pop * d1, pp * d0 + ph * d1 + pop * d2, pp * d1 + stay2 * d2
                m0_c_n = stay0 * m0_c + prb * m1_s0 + prl * m1_c
                m1_s0_n = pp * m0_c + ph * m1_s0 + pop * m2_s1
                m1_c_n = pp * m0_c + ph * m1_c + prb * m2_s0 + prl * m2_c
                m2_s1_n = pp * m1_s0 + stay2 * m2_s1
                m2_s0_n = pp * m1_c + stay2 * m2_s0
                m2_c_n = pp * m1_c + stay2 * m2_c
                m0_c = torch.where(tx_bool, m0_c_n, m0_c)
                m1_s0 = torch.where(tx_bool, m1_s0_n, m1_s0)
                m1_c = torch.where(tx_bool, m1_c_n, m1_c)
                m2_s1 = torch.where(tx_bool, m2_s1_n, m2_s1)
                m2_s0 = torch.where(tx_bool, m2_s0_n, m2_s0)
                m2_c = torch.where(tx_bool, m2_c_n, m2_c)

            b_idx = b_write[:, ti].view(bsz, 2, 1, 1, 1).expand(bsz, 2, 1, self.d_tag, self.dm)
            bw = beta[:, ti].view(bsz, 2, 1, 1, 1)
            kw = k_write[:, ti].view(bsz, 2, 1, self.d_tag, 1)
            vt_e = v_in[:, ti].view(bsz, 2, 1, 1, self.dm)
            m0_b = torch.gather(m0_c, 2, b_idx)
            m1_b = torch.gather(m1_c, 2, b_idx)
            m2_b = torch.gather(m2_c, 2, b_idx)
            d0_eff = torch.where(tx_bool, d0.expand(-1, 2, -1, -1, -1), ones_h)
            m0_c = m0_c.scatter_add(2, b_idx, bw * (kw * (d0_eff * vt_e - (kw * m0_b).sum(dim=-2, keepdim=True))))
            m1_c = m1_c.scatter_add(2, b_idx, torch.where(tx_bool, bw * (kw * (d1 * vt_e - (kw * m1_b).sum(dim=-2, keepdim=True))), torch.zeros_like(m1_b)))
            m2_c = m2_c.scatter_add(2, b_idx, torch.where(tx_bool, bw * (kw * (d2 * vt_e - (kw * m2_b).sum(dim=-2, keepdim=True))), torch.zeros_like(m2_b)))

        reads_scaled = torch.stack(reads, dim=1) * self.head_gain.float().view(1, 1, 2, 1)
        h_rms = h.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        tx_m4 = self.sp_head_mask.view(1, 1, 2, 1).float()
        out_cache = self.op((reads_scaled * (1.0 - tx_m4)).reshape(bsz, seq_len, 2 * self.dm)) * self.read_scale
        out_tx = self.op((reads_scaled * tx_m4).reshape(bsz, seq_len, 2 * self.dm)) * self.read_scale
        yc = torch.tanh(self.ram_alpha_cache).float() * out_cache.float()
        yt_raw = torch.tanh(self.ram_alpha).float() * out_tx.float()
        proj_pos = ((yt_raw * yc).sum(dim=-1, keepdim=True) / yc.pow(2).sum(dim=-1, keepdim=True).add(1e-6)).clamp_min(0.0)
        y = h + (h_rms * (yc + (yt_raw - proj_pos * yc))).to(h.dtype)

        out_state = {
            "d0": d0, "d1": d1, "d2": d2,
            "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
            "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
            "k_hist": next_k_hist, "_xe_hist": next_xe_hist,
            "_sp_prev_id": tok2_next[0], "_sp_prev_p": tok2_next[1],
            "_wg_prev_id": next_wg_prev_id,
        }
        return y, out_state, next_key_hist, {"spp": spp, "beta": beta}


class TinyGPT2SWASavepointLM(nn.Module):
    def __init__(self, d: int = 64, nl: int = 2, nh: int = 4, w: int = 16, dm: int = 32, ram_layer_idx: int = 1) -> None:
        super().__init__()
        self.d, self.nl, self.nh, self.w, self.ram_layer_idx = d, nl, nh, w, ram_layer_idx
        self.emb = nn.Embedding(50257, d)
        self.blocks = nn.ModuleList([CausalSWABlock(d, nh, w) for _ in range(nl)])
        self.ram = SixPlaneSavepointRAM(d=d, n_buckets=64, d_key=64, d_tag=32, dm=dm)
        self.nf = nn.RMSNorm(d)

    def forward(self, ids: torch.Tensor, rec_state: dict[str, Any] | None = None) -> tuple[torch.Tensor, dict[str, Any], dict[str, torch.Tensor]]:
        pos = 0 if rec_state is None else int(rec_state["pos_offset"])
        c, s = _rope_cos_sin(ids.shape[1], self.d // self.nh, pos, ids.device, torch.float32)
        xe = self.emb(ids)
        x = xe
        layer_out = []
        ram_out: dict[str, torch.Tensor] | None = None
        kh_out: torch.Tensor | None = None
        trace: dict[str, torch.Tensor] = {}
        for li, blk in enumerate(self.blocks):
            st_l = None if rec_state is None else rec_state["layers"][li]
            x, ns_l = blk(x, c, s, state=st_l)
            layer_out.append(ns_l)
            if li == self.ram_layer_idx:
                x, ram_out, kh_out, trace = self.ram(
                    x, xe, ids,
                    key_hist=None if rec_state is None else rec_state["ram_key_hist"],
                    state=None if rec_state is None else rec_state["ram"],
                )
        logits = F.linear(self.nf(x), self.emb.weight)
        return logits, {"pos_offset": pos + ids.shape[1], "layers": layer_out, "ram": ram_out, "ram_key_hist": kh_out}, trace


def load_checkpoint(path: Path) -> TinyGPT2SWASavepointLM:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    arch = obj["arch"]
    packed = obj["state_dict"]
    m = TinyGPT2SWASavepointLM(
        d=int(arch["d"]), nl=int(arch["nl"]), nh=int(arch["nh"]),
        w=int(arch["w"]), dm=int(arch["dm"]), ram_layer_idx=int(arch["ram_layer_idx"]),
    )
    sd: dict[str, torch.Tensor] = {}
    for k, v in packed.items():
        if k == "emb.weight_q8":
            sd["emb.weight"] = v.float() * packed["emb.weight_scale"].float().unsqueeze(-1)
        elif k == "emb.weight_scale":
            continue
        elif isinstance(v, torch.Tensor) and v.is_floating_point():
            sd[k] = v.float()
        else:
            sd[k] = v
    res = m.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    m.eval()
    return m


def _clone_state(st: dict[str, Any] | None) -> dict[str, Any] | None:
    if st is None:
        return None
    return {
        "pos_offset": int(st["pos_offset"]),
        "layers": [(k.clone(), v.clone()) for k, v in st["layers"]],
        "ram": {k: v.clone() for k, v in st["ram"].items()},
        "ram_key_hist": st["ram_key_hist"].clone(),
        **({"_iv_tok_pos": int(st["_iv_tok_pos"])} if "_iv_tok_pos" in st else {}),
    }


def _mutate_ram(rec: dict[str, Any], mode: str, donor_rec: dict[str, Any] | None = None) -> None:
    r = rec["ram"]
    if mode == "corrupt_saved_frames_only":
        for pk in PLANES_SAVED:
            r[pk].zero_()
    elif mode == "clear_every_16":
        for pk in PLANES_ALL:
            r[pk].zero_()
    elif mode == "permute_occupied_payloads":
        m_live = r["M0_c"] + r["M1_c"] + r["M2_c"]
        occ = m_live[0].float().pow(2).sum(dim=(0, 2, 3)).sqrt()
        idx = (occ > 1e-4).nonzero(as_tuple=False).flatten()
        if idx.numel() >= 2:
            rolled = torch.roll(idx, shifts=1, dims=0)
            for pk in PLANES_ALL:
                r[pk][0, :, idx] = r[pk][0, :, rolled].clone()
    elif mode == "swap_S0_only":
        assert donor_rec is not None
        rd = donor_rec["ram"]
        for pk in PLANES_SAVED:
            r[pk] = rd[pk].clone()


@torch.no_grad()
def run_ids(model: TinyGPT2SWASavepointLM, ids_list: list[int], *, mode: str = "normal", period: int = 16, rec_state: dict[str, Any] | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    ids = torch.tensor([ids_list], dtype=torch.long)
    if mode == "normal":
        lg, st, _ = model(ids, rec_state=rec_state)
        return lg[0, -1].float(), st
    r_cur = _clone_state(rec_state)
    tok_pos = 0 if r_cur is None else int(r_cur.get("_iv_tok_pos", 0))
    if r_cur is not None and ids.shape[1] > 1 and mode in ("permute_occupied_payloads", "corrupt_saved_frames_only"):
        _mutate_ram(r_cur, mode)
    r_call = None if r_cur is None else {k: v for k, v in r_cur.items() if k != "_iv_tok_pos"}
    last_lg = None
    pos = 0
    while pos < ids.shape[1]:
        rem = period - (tok_pos % period)
        step = min(ids.shape[1] - pos, rem)
        lg_c, r_call, _ = model(ids[:, pos : pos + step], rec_state=r_call)
        last_lg = lg_c[0, -1].float()
        tok_pos += step
        pos += step
        if tok_pos % period == 0 and mode in ("clear_every_16", "permute_occupied_payloads", "corrupt_saved_frames_only"):
            _mutate_ram(r_call, mode)
    assert last_lg is not None and r_call is not None
    r_out = dict(r_call)
    r_out["_iv_tok_pos"] = tok_pos
    return last_lg, r_out


@torch.no_grad()
def _eval_group_list(model: TinyGPT2SWASavepointLM, groups: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    arms_out: dict[str, Any] = {}
    max_chunk_diff = 0.0
    for mode in ARMS:
        live_ok = rb_ok = rel_ok = ow_ok = comp_ok = 0
        for g in groups:
            x_id, y_id, z_id, w_id = g["x_id"], g["y_id"], g["z_id"], g["w_id"]
            if mode == "swap_S0_only":
                lgA, stA = run_ids(model, g["pref_A"], mode="normal_chunked")
                lgB, stB = run_ids(model, g["pref_B"], mode="normal_chunked")
                pA, pB = int(lgA.argmax()), int(lgB.argmax())
                stA_sw = _clone_state(stA); assert stA_sw is not None; _mutate_ram(stA_sw, "swap_S0_only", stB)
                stB_sw = _clone_state(stB); assert stB_sw is not None; _mutate_ram(stB_sw, "swap_S0_only", stA)
                rbA, stA_rb = run_ids(model, [pA] + g["rb_suf"], mode="normal_chunked", rec_state=stA_sw)
                rbB, stB_rb = run_ids(model, [pB] + g["rb_suf"], mode="normal_chunked", rec_state=stB_sw)
                relA, _ = run_ids(model, [pA] + g["rel_suf"], mode="normal_chunked", rec_state=stA_sw)
                relB, _ = run_ids(model, [pB] + g["rel_suf"], mode="normal_chunked", rec_state=stB_sw)
                owA, _ = run_ids(model, [int(rbA.argmax())] + g["ow_suf"], mode="normal_chunked", rec_state=stA_rb)
                owB, _ = run_ids(model, [int(rbB.argmax())] + g["ow_suf"], mode="normal_chunked", rec_state=stB_rb)
                expA, expB = y_id, x_id
            else:
                lgA, stA = run_ids(model, g["pref_A"], mode=mode)
                lgB, stB = run_ids(model, g["pref_B"], mode=mode)
                if mode == "normal_chunked":
                    lgA0, _ = run_ids(model, g["pref_A"], mode="normal")
                    max_chunk_diff = max(max_chunk_diff, float((lgA - lgA0).abs().max().item()))
                pA, pB = int(lgA.argmax()), int(lgB.argmax())
                rbA, stA_rb = run_ids(model, [pA] + g["rb_suf"], mode=mode, rec_state=stA)
                rbB, stB_rb = run_ids(model, [pB] + g["rb_suf"], mode=mode, rec_state=stB)
                relA, _ = run_ids(model, [pA] + g["rel_suf"], mode=mode, rec_state=stA)
                relB, _ = run_ids(model, [pB] + g["rel_suf"], mode=mode, rec_state=stB)
                owA, _ = run_ids(model, [int(rbA.argmax())] + g["ow_suf"], mode=mode, rec_state=stA_rb)
                owB, _ = run_ids(model, [int(rbB.argmax())] + g["ow_suf"], mode=mode, rec_state=stB_rb)
                expA, expB = x_id, y_id
            lf = (pA == z_id and pB == z_id)
            rf = (int(rbA.argmax()) == expA and int(rbB.argmax()) == expB)
            kf = (int(relA.argmax()) == z_id and int(relB.argmax()) == z_id)
            of = (int(owA.argmax()) == w_id and int(owB.argmax()) == w_id)
            live_ok += int(lf); rb_ok += int(rf); rel_ok += int(kf); ow_ok += int(of)
            comp_ok += int(lf and rf and kf and of)
        arms_out[mode] = {"live": live_ok, "rollback": rb_ok, "release": rel_ok, "overwrite": ow_ok, "complete": comp_ok}
    return arms_out, max_chunk_diff


@torch.no_grad()
def _gate_confidence(model: TinyGPT2SWASavepointLM) -> dict[str, Any]:
    r = model.ram
    w1 = F.relu(r.sp_bi1.weight.detach().float())
    w2 = F.relu(r.sp_bi2.weight.detach().float())
    s1 = torch.linalg.vector_norm(w1, ord=2, dim=0).clamp_min(0.10)
    s2 = torch.linalg.vector_norm(w2, ord=2, dim=0).clamp_min(0.10)
    m1 = w1.amax(dim=0)
    m2 = w2.amax(dim=0)
    push_c = float(torch.minimum(m1[0] / s1[0], m2[0] / s2[0]).item())
    rb_c = float(torch.minimum(m1[1] / s1[1], m2[1] / s2[1]).item())
    rel_c = float(torch.minimum(m1[2] / s1[2], m2[2] / s2[2]).item())
    rb_ready = bool(abs(float(r.ram_alpha.item())) >= 1.0)
    rel_ready = bool(
        rb_ready
        and push_c >= 0.50
        and rb_c >= 0.50
        and min(float(m1[0].item()), float(m2[0].item())) >= 0.10
        and min(float(m1[1].item()), float(m2[1].item())) >= 0.10
    )
    return {
        "ram_alpha": round(float(r.ram_alpha.item()), 6),
        "push_c": round(push_c, 6),
        "rb_c": round(rb_c, 6),
        "rel_c": round(rel_c, 6),
        "rb_ready": rb_ready,
        "rel_ready": rel_ready,
    }


@torch.no_grad()
def _eval_nested_release(model: TinyGPT2SWASavepointLM, groups: list[dict[str, Any]], wt103_ids: list[int]) -> dict[str, Any]:
    filler_del = list(wt103_ids[:24])
    if filler_del[-1] != 198:
        filler_del = filler_del[:-1] + [198]
    live_ok = rel_live_ok = direct_rb_ok = nested_rb_ok = delayed_ok = 0
    max_p_rel = 0.0
    for g in groups:
        ok_l = ok_rl = ok_drb = ok_nrb = ok_del = True
        for side in ("A", "B"):
            a = g["pref_" + side]
            old = g["x_id" if side == "A" else "y_id"]
            middle, new = g["z_id"], g["w_id"]
            rel_suf, rb_suf = g["rel_suf"], g["rb_suf"]
            nested = a[:18] + a[10:13] + g["ow_suf"][1:6] + a[18:]

            lo_n, st_n, _ = model(torch.tensor([nested], dtype=torch.long))
            live = int(lo_n[0, -1].argmax().item())
            lo_drb, _, _ = model(torch.tensor([[live] + rb_suf], dtype=torch.long), rec_state=_clone_state(st_n))
            lo_rl, st_rl, tr_rl = model(torch.tensor([[live] + rel_suf], dtype=torch.long), rec_state=_clone_state(st_n))
            rel_pred = int(lo_rl[0, -1].argmax().item())
            max_p_rel = max(max_p_rel, float(tr_rl["spp"][0, :, 3].max().item()))
            lo_nrb, _, _ = model(torch.tensor([[rel_pred] + rb_suf], dtype=torch.long), rec_state=st_rl)
            nrb_pred = int(lo_nrb[0, -1].argmax().item())

            del_suf = [live, 198, 20979, 198] + filler_del + rel_suf[3:]
            lo_drl, st_drl, tr_drl = model(torch.tensor([del_suf], dtype=torch.long), rec_state=_clone_state(st_n))
            drl_pred = int(lo_drl[0, -1].argmax().item())
            max_p_rel = max(max_p_rel, float(tr_drl["spp"][0, :, 3].max().item()))
            lo_drl_rb, _, _ = model(torch.tensor([[drl_pred] + rb_suf], dtype=torch.long), rec_state=st_drl)
            drl_rb_pred = int(lo_drl_rb[0, -1].argmax().item())

            ok_l = ok_l and (live == new)
            ok_rl = ok_rl and (rel_pred == new)
            ok_drb = ok_drb and (int(lo_drb[0, -1].argmax().item()) == middle)
            ok_nrb = ok_nrb and (nrb_pred == old)
            ok_del = ok_del and (drl_pred == new and drl_rb_pred == old)

        live_ok += int(ok_l)
        rel_live_ok += int(ok_rl)
        direct_rb_ok += int(ok_drb)
        nested_rb_ok += int(ok_nrb)
        delayed_ok += int(ok_del)
    return {
        "nested_live": live_ok,
        "live_after_release": rel_live_ok,
        "direct_inner_rollback": direct_rb_ok,
        "rollback_after_inner_release": nested_rb_ok,
        "delayed_release_then_rollback": delayed_ok,
        "max_p_rel": round(max_p_rel, 6),
    }


@torch.no_grad()
def evaluate_checkpoint(ckpt_path: Path, prompts: dict[str, Any], *, include_flen64: bool = True) -> dict[str, Any]:
    t0 = time.time()
    model = load_checkpoint(ckpt_path)
    arms_out, max_chunk_diff = _eval_group_list(model, prompts["groups"])
    nested32 = _eval_nested_release(model, prompts["groups"], prompts["wt103_prose_2048"])
    out: dict[str, Any] = {
        "ckpt": ckpt_path.name,
        "ckpt_bytes": ckpt_path.stat().st_size,
        "ckpt_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "gate_confidence": _gate_confidence(model),
        "max_chunk_vs_normal_logit_diff": max_chunk_diff,
        "arms": arms_out,
        "nested_release": nested32,
    }
    if include_flen64 and "groups_flen64" in prompts:
        arms64, diff64 = _eval_group_list(model, prompts["groups_flen64"])
        nested64 = _eval_nested_release(model, prompts["groups_flen64"], prompts["wt103_prose_2048"])
        out["arms_flen64"] = arms64
        out["max_chunk_vs_normal_logit_diff_flen64"] = diff64
        out["nested_release_flen64"] = nested64
    wt = torch.tensor([prompts["wt103_prose_2048"]], dtype=torch.long)
    _, _, tr_wt = model(wt)
    spp_wt = tr_wt["spp"][0].float()
    beta_wt = tr_wt["beta"][0].float()
    out["prose_wt103_2048"] = {
        "n_tokens": int(spp_wt.shape[0]),
        "prose_hold_min": round(float(spp_wt[:, 0].min().item()), 6),
        "prose_sp_ops_gt_1e3": int(((1.0 - spp_wt[:, 0]) > 1e-3).sum().item()),
        "prose_tx_write_skip_pct": round(float((beta_wt[:, 1] < 1e-3).float().mean().item() * 100.0), 4),
        "prose_all_heads_write_skip_pct": round(float((beta_wt < 1e-3).float().mean().item() * 100.0), 4),
    }
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def _assert_passing_receipt(res: dict[str, Any]) -> None:
    gc = res["gate_confidence"]
    assert gc["rb_ready"] and gc["rel_ready"], f"Release gate disabled: {gc}"
    assert gc["push_c"] >= 0.50 and gc["rb_c"] >= 0.50 and gc["rel_c"] >= 0.50
    assert res["max_chunk_vs_normal_logit_diff"] < 1e-3
    for key in ("arms", "arms_flen64"):
        if key not in res:
            continue
        arms = res[key]
        for arm_name in ("normal", "normal_chunked", "swap_S0_only"):
            assert arms[arm_name] == {"live": 16, "rollback": 16, "release": 16, "overwrite": 16, "complete": 16}
        assert arms["corrupt_saved_frames_only"] == {"live": 16, "rollback": 0, "release": 16, "overwrite": 16, "complete": 0}
        assert arms["permute_occupied_payloads"]["complete"] == 0
        assert arms["clear_every_16"]["complete"] == 0
    for nkey in ("nested_release", "nested_release_flen64"):
        if nkey not in res:
            continue
        nr = res[nkey]
        assert nr["nested_live"] == 16 and nr["live_after_release"] == 16
        assert nr["direct_inner_rollback"] == 16
        assert nr["rollback_after_inner_release"] == 16
        assert nr["delayed_release_then_rollback"] == 16
        assert nr["max_p_rel"] >= 0.90
    prose = res["prose_wt103_2048"]
    assert prose["prose_sp_ops_gt_1e3"] == 0 and prose["prose_hold_min"] == 1.0


def _print_result(res: dict[str, Any]) -> None:
    gc = res["gate_confidence"]
    print(f"Checkpoint: {res['ckpt']} ({res['ckpt_bytes']:,} B, sha256={res['ckpt_sha256'][:16]}..., {res['elapsed_s']}s CPU)")
    print(f"  Gate confidence: push_c={gc['push_c']:.6f} rb_c={gc['rb_c']:.6f} rel_c={gc['rel_c']:.6f} rel_ready={gc['rel_ready']}")
    print(f"  [flen=32 > w=16] max_chunk_vs_normal_logit_diff = {res['max_chunk_vs_normal_logit_diff']:.2e}")
    for mode in ARMS:
        a = res["arms"][mode]
        print(f"    {mode:28s}: live={a['live']:2d}/16 rb={a['rollback']:2d}/16 rel_live={a['release']:2d}/16 ow={a['overwrite']:2d}/16 comp={a['complete']:2d}/16")
    nr32 = res["nested_release"]
    print(
        f"    {'nested_release_continuation':28s}: live={nr32['nested_live']:2d}/16 rel_live={nr32['live_after_release']:2d}/16 "
        f"direct_rb={nr32['direct_inner_rollback']:2d}/16 rel_then_rb={nr32['rollback_after_inner_release']:2d}/16 "
        f"delayed_rel_rb={nr32['delayed_release_then_rollback']:2d}/16 max_p_rel={nr32['max_p_rel']:.4f}"
    )
    if "arms_flen64" in res:
        print(f"  [post-freeze flen=64 > w=16] max_chunk_vs_normal_logit_diff = {res['max_chunk_vs_normal_logit_diff_flen64']:.2e}")
        for mode in ARMS:
            a = res["arms_flen64"][mode]
            print(f"    {mode:28s}: live={a['live']:2d}/16 rb={a['rollback']:2d}/16 rel_live={a['release']:2d}/16 ow={a['overwrite']:2d}/16 comp={a['complete']:2d}/16")
        nr64 = res["nested_release_flen64"]
        print(
            f"    {'nested_release_continuation':28s}: live={nr64['nested_live']:2d}/16 rel_live={nr64['live_after_release']:2d}/16 "
            f"direct_rb={nr64['direct_inner_rollback']:2d}/16 rel_then_rb={nr64['rollback_after_inner_release']:2d}/16 "
            f"delayed_rel_rb={nr64['delayed_release_then_rollback']:2d}/16 max_p_rel={nr64['max_p_rel']:.4f}"
        )
    print(f"  WikiText-103 prose (2,048 tok): {res['prose_wt103_2048']}")


def main() -> None:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Standalone CPU replay of shipped GPT-2 BPE SWA-Savepoint 6-arm interventions.")
    ap.add_argument("--ckpt", type=Path, default=root / "weights" / "swa_savepoint_gpt2_tiny_s202_q8.pt")
    ap.add_argument("--all-seeds", action="store_true")
    ap.add_argument("--weights-dir", type=Path, default=root / "weights")
    ap.add_argument("--prompts", type=Path, default=root / "evidence" / "gpt2_tiny_6arm_prompts.json")
    ap.add_argument("--skip-flen64", action="store_true")
    ap.add_argument("--assert-pass", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    prompts = json.loads(args.prompts.read_text())
    ckpts = sorted(args.weights_dir.glob("swa_savepoint_gpt2_tiny*_q8.pt")) if args.all_seeds else [args.ckpt]
    assert ckpts, f"No checkpoints found in {args.weights_dir}"
    results = [evaluate_checkpoint(c, prompts, include_flen64=not args.skip_flen64) for c in ckpts]
    for res in results:
        _print_result(res)
        if args.assert_pass:
            _assert_passing_receipt(res)
    payload: Any = {"seeds": results} if args.all_seeds else results[0]
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.assert_pass:
        print(f"PASS: {len(results)} shipped checkpoint(s) verified on CPU across all 6 unconfounded arms.")


if __name__ == "__main__":
    main()
