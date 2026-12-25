from __future__ import annotations
import torch, numpy as np, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import hashlib,json
from typing import Any
N_OPS=6
OP_SET,OP_SWAP,OP_ALIAS,OP_CALL,OP_RETURN,OP_NOP=range(6)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
# Only the two reference functions and the tested model class from the cited source
def ref_execute_dict(
    ops: list[int],
    ka: list[int],
    kb: list[int],
    vals: np.ndarray,
    q_idx: int,
    *,
    ignore_swap: bool = False,
    ignore_alias: bool = False,
    ignore_scope: bool = False,
) -> np.ndarray:
    d_v = int(vals.shape[1])
    scopes: list[dict[int, np.ndarray]] = [{}]
    alias_scopes: list[dict[int, int]] = [{}]

    def resolve_alias(v: int) -> int:
        if ignore_alias:
            return v
        cur = v
        seen = {cur}
        for _ in range(4):
            nxt = None
            for asc in reversed(alias_scopes):
                if cur in asc:
                    nxt = asc[cur]
                    break
            if nxt is None or nxt == cur or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    def get_val(v: int) -> np.ndarray:
        for sc in reversed(scopes):
            if v in sc:
                return sc[v]
        return np.zeros(d_v, dtype=np.float32)

    for t, op in enumerate(ops):
        a, b = ka[t], kb[t]
        if op == OP_SET:
            scopes[-1][a] = vals[t].copy()
            alias_scopes[-1][a] = a
        elif op == OP_SWAP and not ignore_swap:
            va = get_val(a).copy()
            vb = get_val(b).copy()
            scopes[-1][a] = vb
            scopes[-1][b] = va
        elif op == OP_ALIAS and not ignore_alias:
            alias_scopes[-1][a] = b
        elif op == OP_CALL and not ignore_scope:
            scopes.append({})
            alias_scopes.append({})
        elif op == OP_RETURN and not ignore_scope:
            if len(scopes) > 1:
                scopes.pop()
                alias_scopes.pop()

    return get_val(resolve_alias(q_idx))


def ref_execute_backward_verify(
    ops: list[int],
    ka: list[int],
    kb: list[int],
    vals: np.ndarray,
    q_idx: int,
) -> np.ndarray:
    seq_len = len(ops)
    d_v = int(vals.shape[1])
    depths = np.zeros(seq_len, dtype=np.int64)
    d = 0
    for t, op in enumerate(ops):
        if op == OP_CALL:
            d += 1
        elif op == OP_RETURN:
            d -= 1
        depths[t] = d
    live = np.zeros(seq_len, dtype=bool)
    rmin = int(depths[-1])
    for t in range(seq_len - 1, -1, -1):
        if int(depths[t]) < rmin:
            rmin = int(depths[t])
        live[t] = int(depths[t]) == rmin

    q_cur = int(q_idx)
    for _ in range(4):
        nxt = q_cur
        for t in range(seq_len - 1, -1, -1):
            if not live[t]:
                continue
            if ops[t] == OP_ALIAS and ka[t] == q_cur:
                nxt = kb[t]
                break
            if ops[t] == OP_SET and ka[t] == q_cur:
                nxt = q_cur
                break
        if nxt == q_cur:
            break
        q_cur = nxt

    for t in range(seq_len - 1, -1, -1):
        if not live[t]:
            continue
        if ops[t] == OP_SET and ka[t] == q_cur:
            return vals[t].copy()
        if ops[t] == OP_SWAP:
            if q_cur == ka[t]:
                q_cur = kb[t]
            elif q_cur == kb[t]:
                q_cur = ka[t]
    return np.zeros(d_v, dtype=np.float32)


class DynamicHouseholderGaugeMemory(nn.Module):
    def __init__(self, n_ops: int = N_OPS, d_emb: int = 16, mode: str = "exact_zero_support") -> None:
        super().__init__()
        self.mode = mode
        self.op_emb = nn.Embedding(n_ops, d_emb)
        self.op_head = nn.Sequential(nn.Linear(d_emb, 16), nn.GELU(), nn.Linear(16, 4))
        self.tau_match = 0.55
        self.gamma_match = 0.15
        self.gamma_scope = 0.85
        self.soft_blend = 0.0

    def _controls(self, ops_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.op_head(self.op_emb(ops_hidden))
        if self.mode == "soft_clamped_stickbreak":
            w_write = torch.sigmoid(raw[..., 0])
            alpha_swap = 2.0 * torch.sigmoid(raw[..., 1])
            beta_alias = torch.sigmoid(raw[..., 2])
            delta_scope = torch.tanh(raw[..., 3])
            return w_write, alpha_swap, beta_alias, delta_scope
        if self.soft_blend > 0.0 and self.training:
            b = self.soft_blend
            w_write = b * torch.sigmoid(raw[..., 0]) + (1.0 - b) * torch.clamp(0.5 + 0.5 * raw[..., 0], 0.0, 1.0)
            alpha_swap = 2.0 * (b * torch.sigmoid(raw[..., 1]) + (1.0 - b) * torch.clamp(0.5 + 0.5 * raw[..., 1], 0.0, 1.0))
            beta_alias = b * torch.sigmoid(raw[..., 2]) + (1.0 - b) * torch.clamp(0.5 + 0.5 * raw[..., 2], 0.0, 1.0)
            d_hard = torch.clamp((raw[..., 3] - 0.35) / 0.65, 0.0, 1.0) - torch.clamp((-raw[..., 3] - 0.35) / 0.65, 0.0, 1.0)
            delta_scope = b * torch.tanh(raw[..., 3]) + (1.0 - b) * d_hard
        else:
            w_write = torch.clamp(0.5 + 0.5 * raw[..., 0], 0.0, 1.0)
            alpha_swap = 2.0 * torch.clamp(0.5 + 0.5 * raw[..., 1], 0.0, 1.0)
            beta_alias = torch.clamp(0.5 + 0.5 * raw[..., 2], 0.0, 1.0)
            delta_scope = torch.clamp((raw[..., 3] - 0.35) / 0.65, 0.0, 1.0) - torch.clamp((-raw[..., 3] - 0.35) / 0.65, 0.0, 1.0)
        return w_write, alpha_swap, beta_alias, delta_scope

    def _match_gate(self, dot: torch.Tensor) -> torch.Tensor:
        if self.mode == "soft_clamped_stickbreak":
            return torch.sigmoid((dot - self.tau_match) / self.gamma_match)
        hard = torch.clamp((dot - self.tau_match) / self.gamma_match, 0.0, 1.0)
        if self.soft_blend > 0.0 and self.training:
            soft = torch.sigmoid((dot - 0.35) / 0.15)
            return self.soft_blend * soft + (1.0 - self.soft_blend) * hard
        return hard

    def _scope_vis_gate(self, diff: torch.Tensor) -> torch.Tensor:
        if self.mode == "soft_clamped_stickbreak":
            return torch.sigmoid((0.5 - diff) / 0.20)
        hard = torch.clamp(1.0 - diff / self.gamma_scope, 0.0, 1.0)
        if self.soft_blend > 0.0 and self.training:
            soft = torch.sigmoid((0.5 - diff) / 0.25)
            return self.soft_blend * soft + (1.0 - self.soft_blend) * hard
        return hard

    def forward(
        self,
        ops_hidden: torch.Tensor,
        ka: torch.Tensor,
        kb: torch.Tensor,
        vals: torch.Tensor,
        q_init: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bs, seq_len, _ = ka.shape
        d_v = vals.shape[-1]
        w_write, alpha_swap, beta_alias, delta_scope = self._controls(ops_hidden)

        depths = torch.cumsum(delta_scope, dim=1)
        vis = torch.empty_like(depths)
        run_min = depths[:, -1]
        for t in range(seq_len - 1, -1, -1):
            d_t = depths[:, t]
            run_min = torch.minimum(run_min, d_t)
            vis[:, t] = self._scope_vis_gate(d_t - run_min)

        q_cur = q_init
        for _ in range(4):
            rem_a = torch.ones(bs, 1, device=ka.device, dtype=ka.dtype)
            q_eff = torch.zeros_like(q_cur)
            for t in range(seq_len - 1, -1, -1):
                dot_a = (q_cur * ka[:, t]).sum(dim=-1, keepdim=True)
                m_a = self._match_gate(dot_a)
                g_al = vis[:, t : t + 1] * beta_alias[:, t : t + 1] * m_a
                g_wr = vis[:, t : t + 1] * w_write[:, t : t + 1] * m_a
                g_eff = torch.clamp(g_al + g_wr, 0.0, 1.0)
                tgt = (g_al * kb[:, t] + g_wr * ka[:, t]) / torch.clamp(g_al + g_wr, min=1e-6)
                q_eff = q_eff + rem_a * g_eff * tgt
                rem_a = rem_a * (1.0 - g_eff)
            q_cur = q_eff + rem_a * q_cur

        if self.mode == "dense_softmax_gauge":
            scores = torch.empty(bs, seq_len, device=ka.device, dtype=ka.dtype)
            for t in range(seq_len - 1, -1, -1):
                vt = vis[:, t]
                dot = (q_cur * ka[:, t]).sum(dim=-1)
                scores[:, t] = 8.0 * dot + 4.0 * w_write[:, t] + 4.0 * vt + 0.05 * float(t)
                r_vec = ka[:, t] - kb[:, t]
                r_norm2 = (r_vec * r_vec).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                proj = (r_vec * q_cur).sum(dim=-1, keepdim=True) / r_norm2
                q_cur = q_cur - (vis[:, t : t + 1] * alpha_swap[:, t : t + 1]) * proj * r_vec
            attn = torch.softmax(scores, dim=-1)
            out = torch.einsum("bt,btv->bv", attn, vals)
            frac = float(((attn > 1e-6) & (attn < 1.0 - 1e-6)).float().mean().item())
            return out, {"fractional_gate_rate": frac}

        out = torch.zeros(bs, d_v, device=vals.device, dtype=vals.dtype)
        rem = torch.ones(bs, 1, device=vals.device, dtype=vals.dtype)
        frac_cnt = 0.0
        tot_cnt = 0.0
        for t in range(seq_len - 1, -1, -1):
            vt = vis[:, t : t + 1]
            dot = (q_cur * ka[:, t]).sum(dim=-1, keepdim=True)
            m_g = self._match_gate(dot)
            g_t = vt * w_write[:, t : t + 1] * m_g
            out = out + rem * g_t * vals[:, t]
            rem = rem * (1.0 - g_t)
            if not self.training:
                frac_cnt += float(((g_t > 0.0) & (g_t < 1.0)).float().sum().item())
                tot_cnt += float(g_t.numel())
            r_vec = ka[:, t] - kb[:, t]
            r_norm2 = (r_vec * r_vec).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            proj = (r_vec * q_cur).sum(dim=-1, keepdim=True) / r_norm2
            q_cur = q_cur - (vt * alpha_swap[:, t : t + 1]) * proj * r_vec

        return out, {"fractional_gate_rate": frac_cnt / max(tot_cnt, 1.0)}



root=Path(__file__).resolve().parent
j=json.loads((root/'controls.json').read_text())
models=[]
for r in j["per_seed"]:
    p=root/r["ckpt_file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['ckpt_sha256']
    d=torch.load(p,map_location='cpu',weights_only=True)
    m=DynamicHouseholderGaugeMemory().eval()
    m.load_state_dict(d['state_dict'])
    perm=torch.as_tensor(d['op_perm']).long()
    models.append((m,perm))
    print(r["seed"],torch.stack(m._controls(perm),1).tolist())

def forward(keys,o,a,b,v,q):
    for m,perm in models:
        inputs=[perm[o],keys[a],keys[b],v]
        yield m(*(t.unsqueeze(0).expand(len(q),*t.shape) for t in inputs),keys[q])[0]

torch.manual_seed(2207)
def payload(n):
    return (torch.randint(2,(n,64))*2-1).float()/8
V=payload(6)
n,L=500,4096
o=[0]*n+(torch.rand(L-n)<.72).long().tolist()
a=list(range(n))+torch.randint(n,(L-n,)).tolist()
b=[(x+y)%n for x,y in zip(a,torch.randint(1,n,(L,)).tolist())]
v=payload(L)
v[torch.tensor(o)!=0]=0
trace=[None]*n
for t,(op,x,y) in enumerate(zip(o,a,b)):
    if op==0: trace[x]=t
    else: trace[x],trace[y]=trace[y],trace[x]
print("swaps, surviving initial",sum(o),sum(i<n for i in trace))
g=torch.randn(512,n)
