from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import run_colab_round2_orthonormal_5arm as r2


@torch.no_grad()
def run_stream_final_state(
    model: r2.ControlledOrthonormalLM,
    body: list[int],
    device: torch.device,
) -> torch.Tensor:
    chunk_len = 2048
    overlap = 32
    S = torch.zeros((1, 1, model.dk, model.dv), device=device, dtype=torch.float32)
    pos = 0
    while pos < len(body):
        end = min(pos + chunk_len, len(body))
        ctx_start = max(0, pos - overlap)
        seg = torch.tensor([body[ctx_start:end]], dtype=torch.long, device=device)
        B, L = seg.shape
        x = model.pre2(model.pre1(model.emb(seg)))
        h = model.ln_mem(x)
        kp = r2.kron_pair_vecs(seg, model.bank_left, model.bank_right)
        W = model.win
        pq = model.ptr_q(h).view(B, L, 4, model.ptr_dim)
        pk = model.ptr_k(h).view(B, L, 4, model.ptr_dim)
        pk_win = F.pad(pk, (0, 0, 0, 0, W - 1, 0)).unfold(1, W, 1).permute(0, 1, 4, 2, 3)
        kp_win = F.pad(kp, (0, 0, W - 1, 0)).unfold(1, W, 1).permute(0, 1, 3, 2)
        scores = torch.einsum("blhd,blwhd->blhw", pq, pk_win) / math.sqrt(model.ptr_dim) + model.rel_bias[None, None, :, :]
        p_i = torch.arange(L, device=device)[:, None]
        o_i = torch.arange(W - 1, -1, -1, device=device)[None, :]
        scores = scores.masked_fill(~((p_i - o_i) >= 0)[None, :, None, :], -1e4)
        probs = F.softmax(scores / 0.12, dim=-1)
        valid_k = (kp_win.norm(dim=-1) > 0.5).to(probs.dtype)
        sim_nn = (torch.einsum("blwd,blud->blwu", kp_win, kp_win) > 0.95).to(probs.dtype) * valid_k.unsqueeze(-1) * valid_k.unsqueeze(-2)
        agg_nn = torch.einsum("blhw,blwu->blhu", probs, sim_nn)
        has_any_nn = agg_nn.max(dim=-1).values > 1e-6
        alpha = F.one_hot(agg_nn.argmax(dim=-1), num_classes=W).to(probs.dtype) * has_any_nn.unsqueeze(-1).to(probs.dtype)
        vecs = torch.einsum("blhw,blwd->blhd", alpha, kp_win)
        vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k1, k2, _, vk = vecs.unbind(2)
        gl = model.gate_head(h)
        gates = (gl > 0.0).to(gl.dtype)
        drop = pos - ctx_start
        k1s, k2s, vks = k1[:, drop:], k2[:, drop:], vk[:, drop:]
        hs = h[:, drop:]
        g_drop = gates[:, drop:]
        if model.variant == "spin_deltaswap":
            g0 = g_drop[:, :, 0]
            fg = g_drop[:, :, 1]
            sg = g_drop[:, :, 2]
            g_copy = fg * (1.0 - sg)
            g_swap = fg * sg
            for t in range(k1s.shape[1]):
                bt = g0[0, t].item()
                ct = g_copy[0, t].item()
                dt = g_swap[0, t].item()
                if bt == 0.0 and ct == 0.0 and dt == 0.0:
                    continue
                k1t = k1s[0, t]
                k2t = k2s[0, t]
                vt = vks[0, t]
                v1 = torch.matmul(k1t, S[0, 0])
                v2 = torch.matmul(k2t, S[0, 0])
                u1 = bt * (vt - v1) + (ct + dt) * (v2 - v1)
                u2 = dt * (v1 - v2)
                S[0, 0] = S[0, 0] + torch.outer(k1t, u1) + torch.outer(k2t, u2)
        elif model.variant == "signed_deltanet":
            rc = model.refl_coef(hs)
            raw_r = rc[..., 0:1] * k1s + rc[..., 1:2] * k2s
            rn = raw_r.norm(dim=-1, keepdim=True)
            krs = raw_r / rn.clamp_min(1e-6)
            scale_r = (rn.squeeze(-1) / math.sqrt(2.0)).clamp(0.0, 1.0)
            g0 = g_drop[:, :, 0]
            g1 = 2.0 * g_drop[:, :, 1] * scale_r
            for t in range(k1s.shape[1]):
                b0 = g0[0, t].item()
                b1 = g1[0, t].item()
                if b0 != 0.0:
                    k1t = k1s[0, t]
                    v1 = torch.matmul(k1t, S[0, 0])
                    S[0, 0] = S[0, 0] + b0 * torch.outer(k1t, vks[0, t] - v1)
                if b1 != 0.0:
                    krt = krs[0, t]
                    vr = torch.matmul(krt, S[0, 0])
                    S[0, 0] = S[0, 0] - b1 * torch.outer(krt, vr)
        elif model.variant == "deltaproduct_2step":
            dc = model.dp_coef(hs)
            raw_1 = dc[..., 0:1] * k1s + dc[..., 1:2] * k2s
            raw_2 = dc[..., 2:3] * k1s + dc[..., 3:4] * k2s
            ka = raw_1 / raw_1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            n2 = raw_2.norm(dim=-1, keepdim=True)
            kb = raw_2 / n2.clamp_min(1e-6)
            sb = (n2.squeeze(-1) / math.sqrt(2.0)).clamp(0.0, 1.0)
            g0 = g_drop[:, :, 0]
            g1 = 2.0 * g_drop[:, :, 1] * sb
            g2 = g_drop[:, :, 2]
            for t in range(k1s.shape[1]):
                b0 = g0[0, t].item()
                c0 = g2[0, t].item()
                b1 = g1[0, t].item()
                if b0 != 0.0 or c0 != 0.0:
                    kat = ka[0, t]
                    k2t = k2s[0, t]
                    v1 = torch.matmul(kat, S[0, 0])
                    v2 = torch.matmul(k2t, S[0, 0])
                    S[0, 0] = S[0, 0] + torch.outer(kat, b0 * (vks[0, t] - v1) + c0 * (v2 - v1))
                if b1 != 0.0:
                    kbt = kb[0, t]
                    vr = torch.matmul(kbt, S[0, 0])
                    S[0, 0] = S[0, 0] - b1 * torch.outer(kbt, vr)
        pos = end
    return S[0, 0]


@torch.no_grad()
def query_var_from_state(
    model: r2.ControlledOrthonormalLM,
    S_mat: torch.Tensor,
    tail_ctx: list[int],
    query_var: tuple[str, str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    qseq = torch.tensor([tail_ctx + r2.encode_query_tokens(query_var)], dtype=torch.long, device=device)
    B, L = qseq.shape
    x = model.pre2(model.pre1(model.emb(qseq)))
    h = model.ln_mem(x)
    kp = r2.kron_pair_vecs(qseq, model.bank_left, model.bank_right)
    W = model.win
    pq = model.ptr_q(h).view(B, L, 4, model.ptr_dim)
    pk = model.ptr_k(h).view(B, L, 4, model.ptr_dim)
    pk_win = F.pad(pk, (0, 0, 0, 0, W - 1, 0)).unfold(1, W, 1).permute(0, 1, 4, 2, 3)
    kp_win = F.pad(kp, (0, 0, W - 1, 0)).unfold(1, W, 1).permute(0, 1, 3, 2)
    scores = torch.einsum("blhd,blwhd->blhw", pq, pk_win) / math.sqrt(model.ptr_dim) + model.rel_bias[None, None, :, :]
    probs = F.softmax(scores / 0.12, dim=-1)
    valid_k = (kp_win.norm(dim=-1) > 0.5).to(probs.dtype)
    sim_nn = (torch.einsum("blwd,blud->blwu", kp_win, kp_win) > 0.95).to(probs.dtype) * valid_k.unsqueeze(-1) * valid_k.unsqueeze(-2)
    agg_nn = torch.einsum("blhw,blwu->blhu", probs, sim_nn)
    alpha = F.one_hot(agg_nn.argmax(dim=-1), num_classes=W).to(probs.dtype)
    vecs = torch.einsum("blhw,blwd->blhd", alpha, kp_win)
    vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    qk = vecs[0, -1, 2]
    mem_q = torch.matmul(qk, S_mat)
    logits = model.read_scale * torch.matmul(mem_q, model.val_codebook.T)
    return mem_q, logits


def build_branching_copy_suite(
    seed: int,
    *,
    fanouts: tuple[int, ...] = (2, 4, 8, 16),
    extra_swaps: int = 32,
    n_pairs: int = 12,
) -> dict[int, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    suite: dict[int, list[dict[str, Any]]] = {}
    for m in fanouts:
        n_vars = m + 4
        pairs = []
        for pi in range(n_pairs):
            chosen = [r2.TEST_VARS[int(i)] for i in rng.choice(len(r2.TEST_VARS), size=n_vars, replace=False)]
            val_picks = [r2.TEST_VALS[int(i)] for i in rng.choice(len(r2.TEST_VALS), size=2, replace=False)]
            val_a, val_b = val_picks[0], val_picks[1]
            distractors = [v for v in r2.TEST_VALS if v != val_a and v != val_b]
            init_other = [distractors[int(rng.integers(0, len(distractors)))] for _ in range(n_vars)]
            root_idx = int(rng.integers(0, n_vars))
            other_idxs = [i for i in range(n_vars) if i != root_idx]
            rng.shuffle(other_idxs)
            branch_targets = other_idxs[: m - 1]
            decoy_idxs = other_idxs[m - 1 :]

            copy_tree: list[tuple[int, int]] = []
            live_pool = [root_idx]
            for dst in branch_targets:
                src = live_pool[int(rng.integers(0, len(live_pool)))]
                copy_tree.append((src, dst))
                live_pool.append(dst)

            mutate_ops: list[tuple[str, int, Any]] = []
            for _ in range(extra_swaps):
                a, b = [int(x) for x in rng.choice(n_vars, size=2, replace=False)]
                mutate_ops.append(("SWAP", a, b))
            sim_live = set(live_pool)
            for _, a, b in mutate_ops:
                a_in, b_in = a in sim_live, b in sim_live
                if a_in and not b_in:
                    sim_live.remove(a)
                    sim_live.add(b)
                elif b_in and not a_in:
                    sim_live.remove(b)
                    sim_live.add(a)
            non_live_after = [i for i in range(n_vars) if i not in sim_live]
            overwritten_decoy = non_live_after[0]
            ov_val = distractors[int(rng.integers(0, len(distractors)))]
            mutate_ops.append(("SET", overwritten_decoy, ov_val))

            def make_prog(payload_val: tuple[str, str], check_exec: bool) -> dict[str, Any]:
                toks: list[int] = []
                lines: list[str] = []
                env: dict[tuple[str, str], tuple[str, str]] = {}
                env_swap_only: dict[tuple[str, str], tuple[str, str]] = {}
                for idx_v, v in enumerate(chosen):
                    val_use = payload_val if idx_v == root_idx else init_other[idx_v]
                    toks.extend(r2.encode_stmt_tokens("SET", v, val_use))
                    lines.append(f"{r2.var_str(v)} = {r2.val_int(val_use)}")
                    env[v] = val_use
                    env_swap_only[v] = val_use
                for src, dst in copy_tree:
                    va, vb = chosen[dst], chosen[src]
                    toks.extend(r2.encode_stmt_tokens("COPY", va, vb))
                    lines.append(f"{r2.var_str(va)} = {r2.var_str(vb)}")
                    env[va] = env[vb]
                    env_swap_only[va], env_swap_only[vb] = env_swap_only[vb], env_swap_only[va]
                for op, a, b in mutate_ops:
                    if op == "SWAP":
                        va, vb = chosen[a], chosen[b]
                        toks.extend(r2.encode_stmt_tokens("SWAP", va, vb))
                        lines.append(f"{r2.var_str(va)}, {r2.var_str(vb)} = {r2.var_str(vb)}, {r2.var_str(va)}")
                        env[va], env[vb] = env[vb], env[va]
                        env_swap_only[va], env_swap_only[vb] = env_swap_only[vb], env_swap_only[va]
                    else:
                        va = chosen[a]
                        toks.extend(r2.encode_stmt_tokens("SET", va, b))
                        lines.append(f"{r2.var_str(va)} = {r2.val_int(b)}")
                        env[va] = b
                        env_swap_only[va] = b
                live_vars = [v for v in chosen if env[v] == payload_val]
                assert len(live_vars) == m, f"Expected {m} live copies, got {len(live_vars)}"
                swap_only_live = sum(1 for v in live_vars if env_swap_only[v] == payload_val)
                assert swap_only_live <= 1
                if check_exec:
                    src_code = "\n".join(lines + [f"print({r2.var_str(v)})" for v in chosen])
                    assert r2.exec_cpython_multi(src_code) == [r2.val_int(env[v]) for v in chosen]
                return {"body_toks": toks, "live_vars": live_vars, "all_vars": chosen, "env": env}

            pa = make_prog(val_a, check_exec=(pi < 2))
            pb = make_prog(val_b, check_exec=(pi < 2))
            assert pa["body_toks"][6 * n_vars :] == pb["body_toks"][6 * n_vars :]
            assert pa["live_vars"] == pb["live_vars"]
            pairs.append({"pa": pa, "pb": pb, "val_a": val_a, "val_b": val_b, "fanout": m})
        suite[m] = pairs
    return suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="/content/strike_ab/out/ckpts_r2v3")
    ap.add_argument("--out", type=str, default="/content/strike_ab/out/branching_copy_marathon_true_duplication.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suite = build_branching_copy_suite(seed=20269001, fanouts=(2, 4, 8, 16), extra_swaps=32, n_pairs=12)

    ckpts = sorted(Path(args.ckpt_dir).glob("*.pt"))
    records = []
    for ck in ckpts:
        blob = torch.load(ck, map_location=device)
        var = blob["variant"]
        if var not in ("spin_deltaswap", "signed_deltanet", "deltaproduct_2step"):
            continue
        seed = int(blob["seed"])
        m = r2.ControlledOrthonormalLM(var).to(device)
        m.load_state_dict(blob["state_dict"])
        m.eval()

        fan_res: dict[str, Any] = {}
        for fan, pairs in suite.items():
            all_m_both_ok = 0
            single_branch_ok = 0
            total_branch_q = 0
            energies: list[float] = []
            min_norms: list[float] = []
            mean_norms: list[float] = []
            cosines: list[float] = []
            margins: list[float] = []
            for item in pairs:
                pair_ok = True
                for p_dict, tgt_val in ((item["pa"], item["val_a"]), (item["pb"], item["val_b"])):
                    body = p_dict["body_toks"]
                    tail = body[-32:]
                    S_mat = run_stream_final_state(m, body, device)
                    tgt_idx = r2.val_to_idx(tgt_val)
                    tgt_vec = m.val_codebook[tgt_idx]
                    branch_norms = []
                    for lv in p_dict["live_vars"]:
                        mem_q, logits = query_var_from_state(m, S_mat, tail, lv, device)
                        pred = int(logits.argmax().item())
                        ok = pred == tgt_idx
                        single_branch_ok += int(ok)
                        total_branch_q += 1
                        if not ok:
                            pair_ok = False
                        nrm = float(mem_q.norm().item())
                        branch_norms.append(nrm)
                        cosines.append(float(torch.dot(mem_q, tgt_vec).item() / max(nrm, 1e-12)))
                        tgt_l = float(logits[tgt_idx].item())
                        mask_o = torch.ones_like(logits, dtype=torch.bool)
                        mask_o[tgt_idx] = False
                        margins.append(tgt_l - float(logits[mask_o].max().item()))
                    energies.append(sum(x * x for x in branch_norms))
                    min_norms.append(min(branch_norms))
                    mean_norms.append(float(np.mean(branch_norms)))
                all_m_both_ok += int(pair_ok)

            fan_res[f"fanout_{fan}"] = {
                "n_pairs": len(pairs),
                "swap_only_oracle_all_m_exact": 0.0,
                "all_m_branches_paired_exact": round(all_m_both_ok / max(len(pairs), 1), 4),
                "per_branch_exact": round(single_branch_ok / max(total_branch_q, 1), 4),
                "mean_total_live_copy_energy_sum_sq": round(float(np.mean(energies)), 4),
                "theoretical_nonexpansive_energy_ceiling": 1.0,
                "theoretical_unit_copy_energy": float(fan),
                "mean_branch_norm": round(float(np.mean(mean_norms)), 5),
                "min_branch_norm": round(float(np.min(min_norms)), 5),
                "mean_cosine_sim": round(float(np.mean(cosines)), 5),
                "mean_margin": round(float(np.mean(margins)), 4),
                "min_margin": round(float(np.min(margins)), 4),
            }

        rec = {
            "ckpt_file": ck.name,
            "ckpt_sha256_prefix": hashlib.sha256(ck.read_bytes()).hexdigest()[:16],
            "variant": var,
            "seed": seed,
            "branching_copy": fan_res,
        }
        records.append(rec)
        f16 = fan_res["fanout_16"]
        f8 = fan_res["fanout_8"]
        f2 = fan_res["fanout_2"]
        print(
            f"BRANCH_COPY {var}|s{seed} "
            f"m=2[acc={f2['all_m_branches_paired_exact']:.3f} E={f2['mean_total_live_copy_energy_sum_sq']:.3f} norm={f2['mean_branch_norm']:.3f}] "
            f"m=8[acc={f8['all_m_branches_paired_exact']:.3f} E={f8['mean_total_live_copy_energy_sum_sq']:.3f} norm={f8['mean_branch_norm']:.3f}] "
            f"m=16[acc={f16['all_m_branches_paired_exact']:.3f} E={f16['mean_total_live_copy_energy_sum_sq']:.3f} norm={f16['mean_branch_norm']:.3f} margin={f16['mean_margin']:.2f}]",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps({
        "experiment": "branching_copy_marathon_true_one_to_many_duplication",
        "elapsed_sec": round(time.time() - t0, 2),
        "records": records,
    }, indent=2))
    print(f"BRANCHING_COPY_DONE out={out_path} count={len(records)} sec={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
