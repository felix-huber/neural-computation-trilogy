from __future__ import annotations
from pathlib import Path
import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from typing import Any
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.manual_seed(2207)
# Forward arithmetic only, from the cited N4 source
def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z_t = z.transpose(dim, -1)
    z_sorted, _ = torch.sort(z_t, dim=-1, descending=True)
    k_range = torch.arange(1, z_t.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cumsum = torch.cumsum(z_sorted, dim=-1)
    support = (1.0 + k_range * z_sorted) > cumsum
    k_z = support.sum(dim=-1, keepdim=True).clamp_min(1)
    tau = (cumsum.gather(-1, k_z - 1) - 1.0) / k_z.to(z.dtype)
    out = torch.clamp(z_t - tau, min=0.0)
    return out.transpose(dim, -1)


def exact_zero_margin_gate(sim: torch.Tensor, tau: float = 0.25, gamma: float = 0.45, alpha: float = 1.0) -> torch.Tensor:
    soft = torch.sigmoid((sim - (tau + 0.5 * gamma)) * 8.0)
    if alpha <= 0.0:
        return soft
    hard = torch.clamp((sim - tau) / gamma, min=0.0, max=1.0)
    ste = hard + (soft - soft.detach())
    if alpha >= 1.0:
        return ste
    return (1.0 - alpha) * soft + alpha * ste


def hard_sigmoid_ste(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    soft = torch.sigmoid(x * 2.0)
    if alpha <= 0.0:
        return soft
    hard = torch.clamp(x * 0.5 + 0.5, min=0.0, max=1.0)
    ste = hard + (soft - soft.detach())
    if alpha >= 1.0:
        return ste
    return (1.0 - alpha) * soft + alpha * ste


def sparsemax_ste(logits: torch.Tensor, scale: float = 2.0, dim: int = -1, alpha: float = 1.0) -> torch.Tensor:
    soft = F.softmax(logits * scale, dim=dim)
    if alpha <= 0.0:
        return soft
    hard = sparsemax(logits * scale, dim=dim)
    ste = hard + (soft - soft.detach())
    if alpha >= 1.0:
        return ste
    return (1.0 - alpha) * soft + alpha * ste


def parallel_mat_scan(mats: torch.Tensor) -> torch.Tensor:
    cur = mats
    seq_len = mats.shape[1]
    step = 1
    while step < seq_len:
        prod = torch.matmul(cur[:, step:], cur[:, :-step])
        cur = torch.cat((cur[:, :step], prod), dim=1)
        step <<= 1
    return cur


def stick_break_read(m: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
    one_minus = (1.0 - m).clamp(min=0.0, max=1.0)
    rev_cum = torch.cumprod(torch.flip(one_minus, dims=[1]), dim=1)
    tail_surv = torch.cat(
        [torch.flip(rev_cum[:, :-1], dims=[1]), torch.ones((m.shape[0], 1), device=m.device, dtype=m.dtype)],
        dim=1,
    )
    attn_w = m * tail_surv
    return torch.einsum("bt,btd->bd", attn_w, vals)


class NativeZeroDecayGaugeAttention(nn.Module):
    def __init__(
        self,
        n_ops: int = 8,
        n_regs: int = 4,
        *,
        mode: str = "native_zero_decay",
    ) -> None:
        super().__init__()
        assert mode in (
            "native_zero_decay",
            "clamped_sigmoid_stickbreak",
            "dense_softmax_gauge",
            "unconstrained_linear_transport",
        )
        self.n_ops = int(n_ops)
        self.n_regs = int(n_regs)
        self.mode = str(mode)
        self.zero_decay = mode in ("native_zero_decay", "unconstrained_linear_transport")
        iu, ju = torch.triu_indices(n_regs, n_regs, offset=1)
        self.register_buffer("triu_i", iu, persistent=False)
        self.register_buffer("triu_j", ju, persistent=False)
        self.n_skew = (n_regs * (n_regs - 1)) // 2
        if mode == "unconstrained_linear_transport":
            self.lin_mats = nn.Parameter(
                torch.eye(n_regs).unsqueeze(0).repeat(n_ops, 1, 1) + torch.randn(n_ops, n_regs, n_regs) * 0.2
            )
        else:
            self.skew_pos = nn.Parameter(torch.randn(n_ops, self.n_skew) * 0.35)
            self.skew_neg = nn.Parameter(torch.randn(n_ops, self.n_skew) * 0.35)
            self.sign_alpha = nn.Parameter(torch.zeros(n_ops))
        self.write_logits = nn.Parameter(torch.zeros(n_ops))
        self.write_reg_logits = nn.Parameter(torch.randn(n_ops, n_regs) * 0.3)
        self.query_reg_logits = nn.Parameter(torch.randn(n_regs, n_regs) * 0.3)
        self.key_tau_raw = nn.Parameter(torch.tensor(0.0))
        if mode == "dense_softmax_gauge":
            self.softmax_temp = nn.Parameter(torch.tensor(6.0))
            self.recency_slope = nn.Parameter(torch.tensor(0.3))
        self.register_buffer("eye_r", torch.eye(n_regs), persistent=False)
        self.register_buffer("anneal_alpha", torch.tensor(1.0))

    def _op_o4_mats(self, skew_pos: torch.Tensor, skew_neg: torch.Tensor, sign_alpha: torch.Tensor) -> torch.Tensor:
        d = self.n_regs
        n = skew_pos.shape[0]
        a_pos = torch.zeros((n, d, d), dtype=torch.float32, device=skew_pos.device)
        a_pos[:, self.triu_i, self.triu_j] = skew_pos
        a_pos = a_pos - a_pos.transpose(-1, -2)
        r_pos = torch.linalg.matrix_exp(a_pos)

        a_neg = torch.zeros((n, d, d), dtype=torch.float32, device=skew_neg.device)
        a_neg[:, self.triu_i, self.triu_j] = skew_neg
        a_neg = a_neg - a_neg.transpose(-1, -2)
        r_neg = torch.linalg.matrix_exp(a_neg)
        diag_neg = torch.ones((d,), dtype=torch.float32, device=a_neg.device)
        diag_neg[-1] = -1.0
        m_neg = r_neg * diag_neg

        p_soft = torch.sigmoid(sign_alpha * 2.0)
        p_hard = (sign_alpha >= 0.0).float()
        p = (p_hard + (p_soft - p_soft.detach())).unsqueeze(-1).unsqueeze(-1)
        return p * r_pos + (1.0 - p) * m_neg

    def _project_b4(self, r_o4: torch.Tensor) -> tuple[torch.Tensor, float]:
        alpha = float(self.anneal_alpha.item())
        if self.mode != "native_zero_decay" or alpha < 0.999:
            return r_o4, 0.0
        s_abs = sparsemax(4.0 * r_o4.abs(), dim=-1)
        sgn = torch.where(r_o4 >= 0.0, torch.ones_like(r_o4), -torch.ones_like(r_o4))
        s_signed = sgn * s_abs
        max_err = (r_o4 - s_signed).abs().amax(dim=(-1, -2))
        orth_err = (torch.matmul(s_signed.transpose(-1, -2), s_signed) - self.eye_r).abs().amax(dim=(-1, -2))
        in_basin = ((max_err < 0.18) & (orth_err < 1e-4)).float()
        eff = r_o4 + (in_basin.unsqueeze(-1).unsqueeze(-1) * (s_signed - r_o4)).detach()
        return eff, float(in_basin.mean().item())

    def op_mats(self) -> tuple[torch.Tensor, float]:
        if self.mode == "unconstrained_linear_transport":
            return self.lin_mats, 0.0
        return self._project_b4(self._op_o4_mats(self.skew_pos, self.skew_neg, self.sign_alpha))

    def op_write_gates(self) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = float(self.anneal_alpha.item()) if self.zero_decay else 0.0
        w = hard_sigmoid_ste(self.write_logits, alpha=alpha)
        k_slot = sparsemax_ste(self.write_reg_logits, scale=2.0, dim=-1, alpha=alpha)
        return w, F.normalize(k_slot, dim=-1, eps=1e-8)

    def query_slots(self, q_idx: torch.Tensor) -> torch.Tensor:
        alpha = float(self.anneal_alpha.item()) if self.zero_decay else 0.0
        q_slot = sparsemax_ste(self.query_reg_logits[q_idx], scale=2.0, dim=-1, alpha=alpha)
        return F.normalize(q_slot, dim=-1, eps=1e-8)

    def forward_parallel(
        self,
        ops: torch.Tensor,
        vals: torch.Tensor,
        q_idx: torch.Tensor,
        var_keys: torch.Tensor | None = None,
        q_var_key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        alpha = float(self.anneal_alpha.item()) if self.zero_decay else 0.0
        t_all, snap_frac = self.op_mats()
        w_all, k_all = self.op_write_gates()
        p_seq = parallel_mat_scan(t_all[ops])
        w_seq = w_all[ops]
        k_seq = k_all[ops]

        if self.mode == "unconstrained_linear_transport":
            k_canon = F.normalize(torch.einsum("btij,btj->bti", p_seq.transpose(-1, -2), k_seq), dim=-1, eps=1e-6)
            q_canon = F.normalize(torch.einsum("bij,bj->bi", p_seq[:, -1].transpose(-1, -2), self.query_slots(q_idx)), dim=-1, eps=1e-6)
        else:
            k_canon = torch.einsum("btij,btj->bti", p_seq.transpose(-1, -2), k_seq)
            q_canon = torch.einsum("bij,bj->bi", p_seq[:, -1].transpose(-1, -2), self.query_slots(q_idx))
        sim_reg = torch.einsum("bi,bti->bt", q_canon, k_canon).abs()

        if self.mode == "dense_softmax_gauge":
            seq_len = ops.shape[1]
            pos = torch.arange(seq_len, device=ops.device, dtype=torch.float32).unsqueeze(0)
            temp = F.softplus(self.softmax_temp) + 2.0
            rec = F.softplus(self.recency_slope)
            score = temp * sim_reg + torch.log(w_seq.clamp_min(1e-6)) + rec * (pos - float(seq_len - 1))
            if var_keys is not None and q_var_key is not None:
                sim_key = torch.einsum("bd,btd->bt", q_var_key, var_keys).abs()
                score = score + temp * sim_key
            attn_w = F.softmax(score, dim=-1)
            out = torch.einsum("bt,btd->bd", attn_w, vals)
            m = attn_w
        else:
            g_reg = exact_zero_margin_gate(sim_reg, tau=0.25, gamma=0.45, alpha=alpha)
            if var_keys is not None and q_var_key is not None:
                sim_key = torch.einsum("bd,btd->bt", q_var_key, var_keys).abs()
                tau_k = 0.50 + 0.10 * torch.tanh(self.key_tau_raw)
                soft_k = torch.sigmoid((sim_key - (tau_k + 0.15)) * 8.0)
                if alpha <= 0.0:
                    g_key = soft_k
                else:
                    hard_k = torch.clamp((sim_key - tau_k) / 0.30, min=0.0, max=1.0)
                    ste_k = hard_k + (soft_k - soft_k.detach())
                    g_key = ste_k if alpha >= 1.0 else (1.0 - alpha) * soft_k + alpha * ste_k
                m = w_seq * g_reg * g_key
            else:
                m = w_seq * g_reg
            out = stick_break_read(m, vals)

        mis_mask = m < 0.5
        mat_mask = m >= 0.5
        orth_err = float((torch.matmul(t_all.transpose(-1, -2), t_all) - self.eye_r).abs().max().item())
        stats = {
            "snap_frac": round(snap_frac, 4),
            "exact_zero_gate_rate": float((m[mis_mask] == 0.0).float().mean().item()) if bool(mis_mask.any()) else 1.0,
            "exact_one_gate_rate": float((m[mat_mask] == 1.0).float().mean().item()) if bool(mat_mask.any()) else 1.0,
            "fractional_gate_rate": float(((m > 0.0) & (m < 1.0)).float().mean().item()),
            "max_mismatch_m": float(m[mis_mask].max().item()) if bool(mis_mask.any()) else 0.0,
            "t_orth_err": orth_err,
        }
        return out, stats

    @torch.no_grad()
    def forward_streaming(
        self,
        ops: torch.Tensor,
        vals: torch.Tensor,
        q_idx: torch.Tensor,
        *,
        chunk_size: int = 1024,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        assert self.mode != "dense_softmax_gauge"
        alpha = float(self.anneal_alpha.item()) if self.zero_decay else 0.0
        bsz, seq_len = ops.shape
        d_pay = vals.shape[-1]
        t_all, snap_frac = self.op_mats()
        w_all, k_all = self.op_write_gates()

        p_cur = torch.eye(self.n_regs, device=ops.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1).clone()
        mem = torch.zeros((bsz, self.n_regs, d_pay), device=ops.device, dtype=torch.float32)

        zero_hits = 0
        mis_total = 0
        one_hits = 0
        mat_total = 0
        frac_hits = 0
        all_total = 0
        max_mis = 0.0
        max_p_norm = 1.0

        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            ops_c = ops[:, start:end]
            vals_c = vals[:, start:end]
            p_loc = parallel_mat_scan(t_all[ops_c])
            p_chunk = torch.matmul(p_loc, p_cur.unsqueeze(1))
            if self.mode == "unconstrained_linear_transport":
                p_norm = float(p_chunk.abs().max().item())
                if math.isfinite(p_norm):
                    max_p_norm = max(max_p_norm, p_norm)
                else:
                    max_p_norm = float("inf")
                k_can = F.normalize(torch.einsum("btij,btj->bti", p_chunk.transpose(-1, -2), k_all[ops_c]), dim=-1, eps=1e-6).abs()
            else:
                k_can = torch.einsum("btij,btj->bti", p_chunk.transpose(-1, -2), k_all[ops_c]).abs()
            w_c = w_all[ops_c]
            m_c = w_c.unsqueeze(-1) * exact_zero_margin_gate(k_can, tau=0.25, gamma=0.45, alpha=alpha)

            mis_m = m_c < 0.5
            mat_m = m_c >= 0.5
            if bool(mis_m.any()):
                zero_hits += int((m_c[mis_m] == 0.0).sum().item())
                mis_total += int(mis_m.sum().item())
                max_mis = max(max_mis, float(m_c[mis_m].max().item()))
            if bool(mat_m.any()):
                one_hits += int((m_c[mat_m] == 1.0).sum().item())
                mat_total += int(mat_m.sum().item())
            frac_hits += int(((m_c > 0.0) & (m_c < 1.0)).sum().item())
            all_total += int(m_c.numel())

            one_minus = (1.0 - m_c).clamp(min=0.0, max=1.0)
            rev_cum = torch.cumprod(torch.flip(one_minus, dims=[1]), dim=1)
            chunk_surv = rev_cum[:, -1]
            tail_surv = torch.cat(
                [torch.flip(rev_cum[:, :-1], dims=[1]), torch.ones((bsz, 1, self.n_regs), device=ops.device, dtype=m_c.dtype)],
                dim=1,
            )
            eff_w = m_c * tail_surv
            chunk_val = torch.einsum("btr,btd->brd", eff_w, vals_c)
            mem = chunk_surv.unsqueeze(-1) * mem + chunk_val
            p_cur = p_chunk[:, -1]

        if self.mode == "unconstrained_linear_transport":
            q_can = F.normalize(torch.einsum("bij,bj->bi", p_cur.transpose(-1, -2), self.query_slots(q_idx)), dim=-1, eps=1e-6).abs()
        else:
            q_can = torch.einsum("bij,bj->bi", p_cur.transpose(-1, -2), self.query_slots(q_idx)).abs()
        out = torch.einsum("bi,bid->bd", q_can, mem)
        orth_err = float((torch.matmul(t_all.transpose(-1, -2), t_all) - self.eye_r).abs().max().item())
        stats = {
            "snap_frac": round(snap_frac, 4),
            "exact_zero_gate_rate": float(zero_hits / max(mis_total, 1)),
            "exact_one_gate_rate": float(one_hits / max(mat_total, 1)),
            "fractional_gate_rate": float(frac_hits / max(all_total, 1)),
            "max_mismatch_m": max_mis,
            "t_orth_err": orth_err,
            "max_p_norm": max_p_norm if math.isfinite(max_p_norm) else 1e38,
        }
        return out, stats



def rounded(sd,mult=1.,preserve=False,factors=None):
    qsd={}
    count=0
    for name,x in sd.items():
        if name=='anneal_alpha':
            qsd[name]=x
            continue
        a=x.reshape(x.shape[0] if x.ndim>1 else 1,-1)
        scale=(a.abs().amax(1,keepdim=True)/7).clamp(min=1e-8)
        if name in ('skew_pos','skew_neg'):
            scale=scale*mult
            if factors:
                for (field,row),fac in factors.items():
                    if field==name:scale[row]*=fac
        code=(a/scale).round().clamp(-7,7)
        if preserve and name=='sign_alpha':
            code[(a<0)&(code==0)]=-1
        v=(code+7).byte().flatten()
        if len(v)%2: v=F.pad(v,(0,1))
        p=v[::2]+16*v[1::2]
        count+=len(p)+2*scale.numel()
        u=torch.stack([p%16,p//16],1).flatten()[:a.numel()].reshape_as(a).float()-7
        qsd[name]=(u*scale.half().float()).reshape_as(x)
    return qsd,count
root=Path(__file__).resolve().parent
pairs=[(0,1),(1,2),(2,3),(0,3)]
