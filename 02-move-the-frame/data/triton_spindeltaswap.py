from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def spindeltaswap_ref(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    B, H, L, DK = q.shape
    DV = v.shape[-1]
    S = torch.zeros((B, H, DK, DV), device=q.device, dtype=torch.float32)
    qf, k1f, k2f, vf = q.float(), k1.float(), k2.float(), v.float()
    bf, gf, df = beta.float(), gamma.float(), delta.float()
    af = alpha.float() if alpha is not None else None
    outs = []
    for t in range(L):
        qt = qf[:, :, t]
        k1t = k1f[:, :, t]
        k2t = k2f[:, :, t]
        vt = vf[:, :, t]
        bt = bf[:, :, t : t + 1]
        gt = gf[:, :, t : t + 1]
        dt = df[:, :, t : t + 1]
        ot = torch.einsum("bhd,bhdv->bhv", qt, S)
        outs.append(ot)
        v1 = torch.einsum("bhd,bhdv->bhv", k1t, S)
        v2 = torch.einsum("bhd,bhdv->bhv", k2t, S)
        u1 = bt * (vt - v1) + (gt + dt) * (v2 - v1)
        u2 = dt * (v1 - v2)
        if af is not None:
            S = af[:, :, t, None, None] * S
        S = S + torch.einsum("bhd,bhv->bhdv", k1t, u1) + torch.einsum("bhd,bhv->bhdv", k2t, u2)
    return torch.stack(outs, dim=2).to(q.dtype)


if HAS_TRITON:
    @triton.jit
    def _spindeltaswap_fwd_kernel(
        Q_ptr, K1_ptr, K2_ptr, V_ptr,
        BETA_ptr, GAMMA_ptr, DELTA_ptr,
        O_ptr, S_CHK_ptr, V1_ptr, V2_ptr,
        L,
        CHUNK: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        sq_bh, sq_l,
        sv_bh, sv_l,
        sg_bh,
        schk_bh, schk_c,
    ):
        bh = tl.program_id(0)
        dk_offs = tl.arange(0, DK)
        dv_offs = tl.arange(0, DV)
        S = tl.zeros((DK, DV), dtype=tl.float32)
        s_idx = dk_offs[:, None] * DV + dv_offs[None, :]
        q_base = bh * sq_bh
        v_base = bh * sv_bh
        g_base = bh * sg_bh
        chk_base = bh * schk_bh

        for t in range(0, L):
            if (t % CHUNK) == 0:
                c = t // CHUNK
                tl.store(S_CHK_ptr + chk_base + c * schk_c + s_idx, S)

            qt = tl.load(Q_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
            k1t = tl.load(K1_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
            k2t = tl.load(K2_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
            bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)
            gt = tl.load(GAMMA_ptr + g_base + t).to(tl.float32)
            dt = tl.load(DELTA_ptr + g_base + t).to(tl.float32)

            ot = tl.sum(S * qt[:, None], axis=0)
            v1 = tl.sum(S * k1t[:, None], axis=0)
            v2 = tl.sum(S * k2t[:, None], axis=0)

            tl.store(O_ptr + v_base + t * sv_l + dv_offs, ot)
            tl.store(V1_ptr + v_base + t * sv_l + dv_offs, v1)
            tl.store(V2_ptr + v_base + t * sv_l + dv_offs, v2)

            u1 = bt * (vt - v1) + (gt + dt) * (v2 - v1)
            u2 = dt * (v1 - v2)
            S = S + k1t[:, None] * u1[None, :] + k2t[:, None] * u2[None, :]

    @triton.jit
    def _spindeltaswap_bwd_kernel(
        Q_ptr, K1_ptr, K2_ptr, V_ptr,
        BETA_ptr, GAMMA_ptr, DELTA_ptr,
        DO_ptr, S_CHK_ptr, V1_ptr, V2_ptr, S_LOC_ptr,
        DQ_ptr, DK1_ptr, DK2_ptr, DV_ptr,
        DBETA_ptr, DGAMMA_ptr, DDELTA_ptr,
        L,
        N_CHUNKS,
        CHUNK: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        sq_bh, sq_l,
        sv_bh, sv_l,
        sg_bh,
        schk_bh, schk_c,
        sloc_bh, sloc_s,
    ):
        bh = tl.program_id(0)
        dk_offs = tl.arange(0, DK)
        dv_offs = tl.arange(0, DV)
        s_idx = dk_offs[:, None] * DV + dv_offs[None, :]
        q_base = bh * sq_bh
        v_base = bh * sv_bh
        g_base = bh * sg_bh
        chk_base = bh * schk_bh
        loc_base = bh * sloc_bh

        dS = tl.zeros((DK, DV), dtype=tl.float32)

        for ci in range(0, N_CHUNKS):
            c = N_CHUNKS - 1 - ci
            t_start = c * CHUNK
            t_end = tl.minimum(t_start + CHUNK, L)
            n_cur = t_end - t_start

            S = tl.load(S_CHK_ptr + chk_base + c * schk_c + s_idx)
            for j in range(0, n_cur):
                t = t_start + j
                tl.store(S_LOC_ptr + loc_base + j * sloc_s + s_idx, S)
                k1t = tl.load(K1_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                k2t = tl.load(K2_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v1 = tl.load(V1_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v2 = tl.load(V2_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)
                gt = tl.load(GAMMA_ptr + g_base + t).to(tl.float32)
                dt = tl.load(DELTA_ptr + g_base + t).to(tl.float32)
                u1 = bt * (vt - v1) + (gt + dt) * (v2 - v1)
                u2 = dt * (v1 - v2)
                S = S + k1t[:, None] * u1[None, :] + k2t[:, None] * u2[None, :]

            for j_rev in range(0, n_cur):
                j = n_cur - 1 - j_rev
                t = t_start + j
                S_t = tl.load(S_LOC_ptr + loc_base + j * sloc_s + s_idx)
                qt = tl.load(Q_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                k1t = tl.load(K1_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                k2t = tl.load(K2_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v1 = tl.load(V1_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v2 = tl.load(V2_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                dot = tl.load(DO_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)
                gt = tl.load(GAMMA_ptr + g_base + t).to(tl.float32)
                dt = tl.load(DELTA_ptr + g_base + t).to(tl.float32)

                u1 = bt * (vt - v1) + (gt + dt) * (v2 - v1)
                u2 = dt * (v1 - v2)

                du1 = tl.sum(dS * k1t[:, None], axis=0)
                du2 = tl.sum(dS * k2t[:, None], axis=0)
                dvt = bt * du1
                dbt = tl.sum(du1 * (vt - v1), axis=0)
                dgt = tl.sum(du1 * (v2 - v1), axis=0)
                ddt = tl.sum((du1 - du2) * (v2 - v1), axis=0)

                dv1 = -(bt + gt + dt) * du1 + dt * du2
                dv2 = (gt + dt) * du1 - dt * du2
                dk1t = tl.sum(dS * u1[None, :], axis=1) + tl.sum(S_t * dv1[None, :], axis=1)
                dk2t = tl.sum(dS * u2[None, :], axis=1) + tl.sum(S_t * dv2[None, :], axis=1)
                dqt = tl.sum(S_t * dot[None, :], axis=1)

                tl.store(DQ_ptr + q_base + t * sq_l + dk_offs, dqt)
                tl.store(DK1_ptr + q_base + t * sq_l + dk_offs, dk1t)
                tl.store(DK2_ptr + q_base + t * sq_l + dk_offs, dk2t)
                tl.store(DV_ptr + v_base + t * sv_l + dv_offs, dvt)
                tl.store(DBETA_ptr + g_base + t, dbt)
                tl.store(DGAMMA_ptr + g_base + t, dgt)
                tl.store(DDELTA_ptr + g_base + t, ddt)

                dS = dS + qt[:, None] * dot[None, :] + k1t[:, None] * dv1[None, :] + k2t[:, None] * dv2[None, :]

    @triton.jit
    def _deltanet_only_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, BETA_ptr,
        O_ptr, S_CHK_ptr, V1_ptr,
        L,
        CHUNK: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        sq_bh, sq_l,
        sv_bh, sv_l,
        sg_bh,
        schk_bh, schk_c,
    ):
        bh = tl.program_id(0)
        dk_offs = tl.arange(0, DK)
        dv_offs = tl.arange(0, DV)
        S = tl.zeros((DK, DV), dtype=tl.float32)
        s_idx = dk_offs[:, None] * DV + dv_offs[None, :]
        q_base = bh * sq_bh
        v_base = bh * sv_bh
        g_base = bh * sg_bh
        chk_base = bh * schk_bh

        for t in range(0, L):
            if (t % CHUNK) == 0:
                c = t // CHUNK
                tl.store(S_CHK_ptr + chk_base + c * schk_c + s_idx, S)

            qt = tl.load(Q_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
            kt = tl.load(K_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
            bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)

            ot = tl.sum(S * qt[:, None], axis=0)
            v1 = tl.sum(S * kt[:, None], axis=0)

            tl.store(O_ptr + v_base + t * sv_l + dv_offs, ot)
            tl.store(V1_ptr + v_base + t * sv_l + dv_offs, v1)

            u1 = bt * (vt - v1)
            S = S + kt[:, None] * u1[None, :]

    @triton.jit
    def _deltanet_only_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, BETA_ptr,
        DO_ptr, S_CHK_ptr, V1_ptr, S_LOC_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DBETA_ptr,
        L,
        N_CHUNKS,
        CHUNK: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        sq_bh, sq_l,
        sv_bh, sv_l,
        sg_bh,
        schk_bh, schk_c,
        sloc_bh, sloc_s,
    ):
        bh = tl.program_id(0)
        dk_offs = tl.arange(0, DK)
        dv_offs = tl.arange(0, DV)
        s_idx = dk_offs[:, None] * DV + dv_offs[None, :]
        q_base = bh * sq_bh
        v_base = bh * sv_bh
        g_base = bh * sg_bh
        chk_base = bh * schk_bh
        loc_base = bh * sloc_bh

        dS = tl.zeros((DK, DV), dtype=tl.float32)

        for ci in range(0, N_CHUNKS):
            c = N_CHUNKS - 1 - ci
            t_start = c * CHUNK
            t_end = tl.minimum(t_start + CHUNK, L)
            n_cur = t_end - t_start

            S = tl.load(S_CHK_ptr + chk_base + c * schk_c + s_idx)
            for j in range(0, n_cur):
                t = t_start + j
                tl.store(S_LOC_ptr + loc_base + j * sloc_s + s_idx, S)
                kt = tl.load(K_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v1 = tl.load(V1_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)
                u1 = bt * (vt - v1)
                S = S + kt[:, None] * u1[None, :]

            for j_rev in range(0, n_cur):
                j = n_cur - 1 - j_rev
                t = t_start + j
                S_t = tl.load(S_LOC_ptr + loc_base + j * sloc_s + s_idx)
                qt = tl.load(Q_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                kt = tl.load(K_ptr + q_base + t * sq_l + dk_offs).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                v1 = tl.load(V1_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                dot = tl.load(DO_ptr + v_base + t * sv_l + dv_offs).to(tl.float32)
                bt = tl.load(BETA_ptr + g_base + t).to(tl.float32)

                u1 = bt * (vt - v1)
                du1 = tl.sum(dS * kt[:, None], axis=0)
                dvt = bt * du1
                dbt = tl.sum(du1 * (vt - v1), axis=0)
                dv1 = -bt * du1
                dkt = tl.sum(dS * u1[None, :], axis=1) + tl.sum(S_t * dv1[None, :], axis=1)
                dqt = tl.sum(S_t * dot[None, :], axis=1)

                tl.store(DQ_ptr + q_base + t * sq_l + dk_offs, dqt)
                tl.store(DK_ptr + q_base + t * sq_l + dk_offs, dkt)
                tl.store(DV_ptr + v_base + t * sv_l + dv_offs, dvt)
                tl.store(DBETA_ptr + g_base + t, dbt)

                dS = dS + qt[:, None] * dot[None, :] + kt[:, None] * dv1[None, :]


class _SpinDeltaSwapFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k1, k2, v, beta, gamma, delta):
        B, H, L, DK = q.shape
        DV = v.shape[-1]
        chunk = 32
        n_chunks = (L + chunk - 1) // chunk
        qc = q.contiguous().float()
        k1c = k1.contiguous().float()
        k2c = k2.contiguous().float()
        vc = v.contiguous().float()
        bc = beta.contiguous().float()
        gc = gamma.contiguous().float()
        dc = delta.contiguous().float()

        out = torch.empty((B, H, L, DV), device=q.device, dtype=torch.float32)
        v1 = torch.empty((B, H, L, DV), device=q.device, dtype=torch.float32)
        v2 = torch.empty((B, H, L, DV), device=q.device, dtype=torch.float32)
        s_chk = torch.empty((B, H, n_chunks, DK, DV), device=q.device, dtype=torch.float32)

        _spindeltaswap_fwd_kernel[(B * H,)](
            qc, k1c, k2c, vc, bc, gc, dc,
            out, s_chk, v1, v2,
            L,
            CHUNK=chunk, DK=DK, DV=DV,
            sq_bh=L * DK, sq_l=DK,
            sv_bh=L * DV, sv_l=DV,
            sg_bh=L,
            schk_bh=n_chunks * DK * DV, schk_c=DK * DV,
        )
        ctx.save_for_backward(qc, k1c, k2c, vc, bc, gc, dc, s_chk, v1, v2)
        ctx.meta = (B, H, L, DK, DV, chunk, n_chunks, q.dtype)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        qc, k1c, k2c, vc, bc, gc, dc, s_chk, v1, v2 = ctx.saved_tensors
        B, H, L, DK, DV, chunk, n_chunks, orig_dtype = ctx.meta
        doc = do.contiguous().float()
        dq = torch.empty_like(qc)
        dk1 = torch.empty_like(k1c)
        dk2 = torch.empty_like(k2c)
        dv = torch.empty_like(vc)
        db = torch.empty_like(bc)
        dg = torch.empty_like(gc)
        dd = torch.empty_like(dc)
        s_loc = torch.empty((B * H, chunk, DK, DV), device=qc.device, dtype=torch.float32)

        _spindeltaswap_bwd_kernel[(B * H,)](
            qc, k1c, k2c, vc, bc, gc, dc,
            doc, s_chk, v1, v2, s_loc,
            dq, dk1, dk2, dv, db, dg, dd,
            L, n_chunks,
            CHUNK=chunk, DK=DK, DV=DV,
            sq_bh=L * DK, sq_l=DK,
            sv_bh=L * DV, sv_l=DV,
            sg_bh=L,
            schk_bh=n_chunks * DK * DV, schk_c=DK * DV,
            sloc_bh=chunk * DK * DV, sloc_s=DK * DV,
        )
        return (
            dq.to(orig_dtype),
            dk1.to(orig_dtype),
            dk2.to(orig_dtype),
            dv.to(orig_dtype),
            db.to(orig_dtype),
            dg.to(orig_dtype),
            dd.to(orig_dtype),
        )


def spindeltaswap_scan(
    q: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    DK = q.shape[-1]
    DV = v.shape[-1]
    if HAS_TRITON and q.is_cuda and (DK & (DK - 1)) == 0 and (DV & (DV - 1)) == 0 and DK <= 128 and DV <= 128:
        return _SpinDeltaSwapFn.apply(q, k1, k2, v, beta, gamma, delta)
    return spindeltaswap_ref(q, k1, k2, v, beta, gamma, delta)


class _DeltaNetOnlyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta):
        B, H, L, DK = q.shape
        DV = v.shape[-1]
        chunk = 32
        n_chunks = (L + chunk - 1) // chunk
        qc = q.contiguous().float()
        kc = k.contiguous().float()
        vc = v.contiguous().float()
        bc = beta.contiguous().float()

        out = torch.empty((B, H, L, DV), device=q.device, dtype=torch.float32)
        v1 = torch.empty((B, H, L, DV), device=q.device, dtype=torch.float32)
        s_chk = torch.empty((B, H, n_chunks, DK, DV), device=q.device, dtype=torch.float32)

        _deltanet_only_fwd_kernel[(B * H,)](
            qc, kc, vc, bc,
            out, s_chk, v1,
            L,
            CHUNK=chunk, DK=DK, DV=DV,
            sq_bh=L * DK, sq_l=DK,
            sv_bh=L * DV, sv_l=DV,
            sg_bh=L,
            schk_bh=n_chunks * DK * DV, schk_c=DK * DV,
        )
        ctx.save_for_backward(qc, kc, vc, bc, s_chk, v1)
        ctx.meta = (B, H, L, DK, DV, chunk, n_chunks, q.dtype)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        qc, kc, vc, bc, s_chk, v1 = ctx.saved_tensors
        B, H, L, DK, DV, chunk, n_chunks, orig_dtype = ctx.meta
        doc = do.contiguous().float()
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dv = torch.empty_like(vc)
        db = torch.empty_like(bc)
        s_loc = torch.empty((B * H, chunk, DK, DV), device=qc.device, dtype=torch.float32)

        _deltanet_only_bwd_kernel[(B * H,)](
            qc, kc, vc, bc,
            doc, s_chk, v1, s_loc,
            dq, dk, dv, db,
            L, n_chunks,
            CHUNK=chunk, DK=DK, DV=DV,
            sq_bh=L * DK, sq_l=DK,
            sv_bh=L * DV, sv_l=DV,
            sg_bh=L,
            schk_bh=n_chunks * DK * DV, schk_c=DK * DV,
            sloc_bh=chunk * DK * DV, sloc_s=DK * DV,
        )
        return dq.to(orig_dtype), dk.to(orig_dtype), dv.to(orig_dtype), db.to(orig_dtype)


def deltanet_only_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    DK = q.shape[-1]
    DV = v.shape[-1]
    if HAS_TRITON and q.is_cuda and (DK & (DK - 1)) == 0 and (DV & (DV - 1)) == 0 and DK <= 128 and DV <= 128:
        return _DeltaNetOnlyFn.apply(q, k, v, beta)
    z = torch.zeros_like(beta)
    return spindeltaswap_ref(q, k, k, v, beta, z, z)


def self_test(bench_json: str = "") -> None:
    import argparse
    import json
    import statistics
    import time
    from pathlib import Path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    B, H, L, DK, DV = 2, 4, 70, 64, 64
    q = torch.randn(B, H, L, DK, device=device, requires_grad=True)
    k1 = torch.nn.functional.normalize(torch.randn(B, H, L, DK, device=device), dim=-1).detach().requires_grad_(True)
    k2 = torch.nn.functional.normalize(torch.randn(B, H, L, DK, device=device), dim=-1).detach().requires_grad_(True)
    v = torch.randn(B, H, L, DV, device=device, requires_grad=True)
    beta = torch.rand(B, H, L, device=device, requires_grad=True)
    gamma = torch.rand(B, H, L, device=device, requires_grad=True)
    delta = torch.rand(B, H, L, device=device, requires_grad=True)

    o_ref = spindeltaswap_ref(q, k1, k2, v, beta, gamma, delta)
    g_out = torch.randn_like(o_ref)
    grads_ref = torch.autograd.grad(o_ref, (q, k1, k2, v, beta, gamma, delta), g_out)

    o_tri = spindeltaswap_scan(q, k1, k2, v, beta, gamma, delta)
    grads_tri = torch.autograd.grad(o_tri, (q, k1, k2, v, beta, gamma, delta), g_out)

    fwd_err = float((o_ref - o_tri).abs().max().item())
    bwd_errs = [float((a - b).abs().max().item()) for a, b in zip(grads_ref, grads_tri)]
    assert fwd_err < 1e-4, f"spin fwd mismatch: {fwd_err}"
    assert max(bwd_errs) < 5e-4, f"spin bwd mismatch: {bwd_errs}"

    z0 = torch.zeros_like(beta)
    o_dn_ref = spindeltaswap_ref(q, k1, k1, v, beta, z0, z0)
    grads_dn_ref = torch.autograd.grad(o_dn_ref, (q, k1, v, beta), g_out)
    o_dn_tri = deltanet_only_scan(q, k1, v, beta)
    grads_dn_tri = torch.autograd.grad(o_dn_tri, (q, k1, v, beta), g_out)
    dn_fwd_err = float((o_dn_ref - o_dn_tri).abs().max().item())
    dn_bwd_errs = [float((a - b).abs().max().item()) for a, b in zip(grads_dn_ref, grads_dn_tri)]
    assert dn_fwd_err < 1e-4, f"dn fwd mismatch: {dn_fwd_err}"
    assert max(dn_bwd_errs) < 5e-4, f"dn bwd mismatch: {dn_bwd_errs}"
    print(
        f"TRITON_DUAL_KERNEL_TEST device={device} has_triton={HAS_TRITON} "
        f"spin_fwd={fwd_err:.2e} spin_bwd={max(bwd_errs):.2e} "
        f"dn_fwd={dn_fwd_err:.2e} dn_bwd={max(dn_bwd_errs):.2e}",
        flush=True,
    )

    if device.type == "cuda":
        rows = []
        for L2 in (128, 256, 512, 1024):
            B2, H2 = 16, 4
            q2 = torch.randn(B2, H2, L2, 64, device=device, requires_grad=True)
            k12 = torch.nn.functional.normalize(torch.randn(B2, H2, L2, 64, device=device), dim=-1).detach().requires_grad_(True)
            k22 = torch.nn.functional.normalize(torch.randn(B2, H2, L2, 64, device=device), dim=-1).detach().requires_grad_(True)
            v2 = torch.randn(B2, H2, L2, 64, device=device, requires_grad=True)
            b2 = torch.rand(B2, H2, L2, device=device, requires_grad=True)
            g2 = torch.rand(B2, H2, L2, device=device, requires_grad=True)
            d2 = torch.rand(B2, H2, L2, device=device, requires_grad=True)

            def bench_fn(fn):
                for _ in range(5):
                    out = fn()
                    out.sum().backward()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                times = []
                for _ in range(30):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = fn()
                    out.sum().backward()
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                return round(statistics.mean(times), 3), round(statistics.stdev(times), 3), round(peak_mb, 2)

            spin_m, spin_sd, spin_mb = bench_fn(lambda: spindeltaswap_scan(q2, k12, k22, v2, b2, g2, d2))
            dn_m, dn_sd, dn_mb = bench_fn(lambda: deltanet_only_scan(q2, k12, v2, b2))
            ratio = round(spin_m / max(dn_m, 1e-6), 4)
            rows.append({
                "B": B2, "H": H2, "L": L2, "DK": 64, "DV": 64,
                "spindeltaswap_ms_mean": spin_m, "spindeltaswap_ms_std": spin_sd, "spindeltaswap_peak_mb": spin_mb,
                "standalone_deltanet_ms_mean": dn_m, "standalone_deltanet_ms_std": dn_sd, "standalone_deltanet_peak_mb": dn_mb,
                "ratio_spin_over_standalone_deltanet": ratio,
            })
            print(
                f"BENCH L={L2}: SpinDeltaSwap={spin_m:.3f}+-{spin_sd:.3f}ms ({spin_mb:.1f}MB) | "
                f"StandaloneDeltaNet={dn_m:.3f}+-{dn_sd:.3f}ms ({dn_mb:.1f}MB) | ratio={ratio:.3f}x",
                flush=True,
            )
        if bench_json:
            Path(bench_json).write_text(json.dumps({
                "gpu_name": torch.cuda.get_device_name(0),
                "spin_fwd_err": fwd_err,
                "spin_max_bwd_err": max(bwd_errs),
                "standalone_deltanet_fwd_err": dn_fwd_err,
                "standalone_deltanet_max_bwd_err": max(dn_bwd_errs),
                "rows": rows,
            }, indent=2))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-json", type=str, default="")
    ns = ap.parse_args()
    self_test(bench_json=ns.bench_json)
