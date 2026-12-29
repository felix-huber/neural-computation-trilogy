from __future__ import annotations
from pathlib import Path
import math,torch,itertools,hashlib,json
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
torch.set_num_threads(1)
N_OPS=6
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



class Separated(DynamicHouseholderGaugeMemory):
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
            m_b = self._match_gate((q_cur * kb[:, t]).sum(dim=-1,keepdim=True))
            ga = vt * 0.5 * alpha_swap[:, t:t+1] * m_g
            gb = vt * 0.5 * alpha_swap[:, t:t+1] * m_b
            q_cur = (1-ga)*((1-gb)*q_cur+gb*ka[:,t])+ga*kb[:,t]

        return out, {"fractional_gate_rate": frac_cnt / max(tot_cnt, 1.0)}



d=Path(__file__).resolve().parent
j=json.loads((d/'controls.json').read_text())
models=[]
torch.set_grad_enabled(False)
for row in j["per_seed"]:
    f=d/row["ckpt_file"]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row["ckpt_sha256"]
    ck=torch.load(f,weights_only=True,map_location="cpu")
    perm=torch.tensor(ck["op_perm"])
    assert sorted(perm.tolist())==list(range(6)) and perm.tolist()==row["op_perm"]
    duo=[]
    for typ in (DynamicHouseholderGaugeMemory,Separated):
        m=typ().eval()
        m.load_state_dict(ck["state_dict"],strict=True)
        controls=torch.stack(m._controls(perm),dim=1)
        assert controls.tolist()==[[1,0,0,0],[0,2,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,-1],[0,0,0,int(ck['seed']==43)]]
        duo.append(m)
    print("model",ck["seed"],sum(p.numel() for p in m.parameters()),perm.tolist())
    models.append((perm,duo))
def check(name,bank,programs,queries,correct,strict=True):
    ops,ka,kb,vi=torch.tensor(programs).unbind(-1)
    target=vals[correct]
    pred=[]
    for perm,duo in models:
        rows=[]
        for m in duo:
            y,_=m(perm[ops],bank[ka],bank[kb],vals[vi],bank[queries])
            rows.append(y)
        pred.append(torch.stack(rows))
    p=torch.stack(pred)
    assert torch.equal(p[0],p[1]) and torch.equal(p[0],p[2])
    print(name,"per seed orig/fix exact",p.eq(target).all(-1).sum(-1)[0].tolist(),"of",len(programs),"maxL2",torch.linalg.vector_norm(p[0]-target,dim=-1).amax(-1).tolist())
    if strict:assert torch.equal(p[0,1],target)
    return p[0]
rng=np.random.default_rng(501714)
vals=torch.tensor(rng.choice([-0.125,0.125],size=(8192,64)),dtype=torch.float32)
vals[0]=0
def setv(a,i):return [0,a,a,i]
def swap(a,b):return [1,a,b,0]
def alias(a,b):return [2,a,b,0]
def bank(n,orth):
    x=rng.normal(size=(n,512))
    return torch.tensor(np.linalg.qr(x.T)[0].T.copy() if orth else x/np.linalg.norm(x,axis=1,keepdims=True),dtype=torch.float32)
for repeats in (2,16,128,1024,8192):
    keys=torch.eye(4,512)
    theta=math.pi/(2*repeats)
    u=keys[0]; v=keys[1]; c=math.sin(theta)*u+math.cos(theta)*v
    K=torch.stack([keys[2]+u,keys[2]-u,keys[3]+c,keys[3]-c])/math.sqrt(2)
    prog=[setv(i,i+1) for i in range(4)]+[swap(0,1),swap(2,3)]*repeats
    p=check("commuting "+str(repeats)+" coherence "+str(float((K@K.T-torch.eye(4)).abs().max())),K,[prog]*4,list(range(4)),[1,2,3,4])
    assert torch.equal(p[0],vals[[2,1,4,3]])
for n,orth in [(500,True),(500,False),(1024,False)]:
    K=bank(n,orth)
    mu=(K@K.T-torch.eye(n)).abs().max().item()
    assert mu<.55
    programs=[]; queries=[]; truth=[]
    for t in range(8):
        regs=np.arange(1,n+1)
        prog=[setv(i,i+1) for i in range(n)]
        for idx in range(n,4095):
            a,b=rng.choice(n,2,replace=False).tolist()
            if rng.random()<.30:
                regs[a]=idx+1;prog.append(setv(a,idx+1))
            else:
                regs[a],regs[b]=regs[b],regs[a];prog.append(swap(a,b))
        a,b=rng.choice(n,2,replace=False).tolist()
        for last,q,answer in [([5,a,b,0],a,regs[a]),(swap(a,b),a,regs[b]),([5,a,b,0],b,regs[b])]:
            programs.append(prog+[last]);queries.append(q);truth.append(int(answer))
    panel=check("fresh "+str((n,orth,mu)),K,programs,queries,truth)
    assert panel[0].eq(vals[truth]).all(-1).sum().item()==(24 if orth else int(n==500))
