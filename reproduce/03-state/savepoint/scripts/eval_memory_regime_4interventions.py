from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_HARNESS_PATH = REPO_ROOT / "scripts" / "run_stateformer_125m_6arm_h100.py"

INTERVENTION_NAMES: tuple[str, ...] = (
    "normal",
    "clear_every_16",
    "permute_occupied_payloads",
    "corrupt_saved_frames_only",
)
LIVE_RAM_KEYS: tuple[str, ...] = ("K", "V", "occ")
SAVED_RAM_KEYS: tuple[str, ...] = (
    "S0_K",
    "S0_V",
    "S0_occ",
    "S0_valid",
    "S1_K",
    "S1_V",
    "S1_occ",
    "S1_valid",
)
ALL_RAM_STATE_KEYS: tuple[str, ...] = LIVE_RAM_KEYS + SAVED_RAM_KEYS


def _load_main_harness() -> Any:
    mod_name = "sf_125m_6arm_h100_mem4_mod"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, str(MAIN_HARNESS_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_frac(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isnan(float(val)):
        return float(val)
    if not isinstance(val, str) or "/" not in val:
        return None
    parts = val.strip().split("/")
    if len(parts) != 2:
        return None
    try:
        num, den = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if den <= 0:
        return None
    return float(num) / float(den)


def _cow_recompute_views_inplace(ram_st: dict[str, Any]) -> None:
    if not ("depth" in ram_st and "V0" in ram_st and "M0" in ram_st):
        return
    v0, v1, v2 = ram_st["V0"], ram_st["V1"], ram_st["V2"]
    m0, m1, m2 = ram_st["M0"], ram_st["M1"], ram_st["M2"]
    depth = ram_st["depth"]
    p0 = m0
    eff0 = v0
    p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
    eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
    p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
    eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1
    d0, d1, d2 = depth[:, 0:1], depth[:, 1:2], depth[:, 2:3]
    p_eff = (d0 * p0 + d1 * p1 + d2 * p2).clamp(0.0, 1.0)
    v_eff = d0.unsqueeze(-1) * eff0 + d1.unsqueeze(-1) * eff1 + d2.unsqueeze(-1) * eff2
    s0_v = d1.unsqueeze(-1) * eff0 + d2.unsqueeze(-1) * eff1
    s0_occ = (d1 * p0 + d2 * p1).clamp(0.0, 1.0)
    s1_v = d2.unsqueeze(-1) * eff0
    s1_occ = (d2 * p0).clamp(0.0, 1.0)
    if isinstance(ram_st.get("V"), torch.Tensor):
        ram_st["V"].copy_(v_eff)
    if isinstance(ram_st.get("occ"), torch.Tensor):
        ram_st["occ"].copy_(p_eff)
    if isinstance(ram_st.get("S0_V"), torch.Tensor):
        ram_st["S0_V"].copy_(s0_v)
    if isinstance(ram_st.get("S0_occ"), torch.Tensor):
        ram_st["S0_occ"].copy_(s0_occ)
    if isinstance(ram_st.get("S0_valid"), torch.Tensor):
        ram_st["S0_valid"].copy_((d1 + d2).clamp(0.0, 1.0))
    if isinstance(ram_st.get("S1_V"), torch.Tensor):
        ram_st["S1_V"].copy_(s1_v)
    if isinstance(ram_st.get("S1_occ"), torch.Tensor):
        ram_st["S1_occ"].copy_(s1_occ)
    if isinstance(ram_st.get("S1_valid"), torch.Tensor):
        ram_st["S1_valid"].copy_(d2.clamp(0.0, 1.0))


def _kolmo_recompute_views_inplace(ram_st: dict[str, Any]) -> None:
    if not ("M0_c" in ram_st and "O0_c" in ram_st and "d0" in ram_st):
        return
    m0_c, m1_s0, m1_c = ram_st["M0_c"], ram_st["M1_s0"], ram_st["M1_c"]
    m2_s1, m2_s0, m2_c = ram_st["M2_s1"], ram_st["M2_s0"], ram_st["M2_c"]
    o0_c, o1_s0, o1_c = ram_st["O0_c"], ram_st["O1_s0"], ram_st["O1_c"]
    o2_s1, o2_s0, o2_c = ram_st["O2_s1"], ram_st["O2_s0"], ram_st["O2_c"]
    d1, d2 = ram_st["d1"], ram_st["d2"]
    u1 = torch.maximum(o1_s0, o1_c)
    u2 = torch.maximum(torch.maximum(o2_s1, o2_s0), o2_c)
    if isinstance(ram_st.get("V"), torch.Tensor):
        ram_st["V"].copy_(m0_c + m1_c + m2_c)
    if isinstance(ram_st.get("occ"), torch.Tensor):
        ram_st["occ"].copy_((o0_c + o1_c + o2_c).clamp(0.0, 1.0))
    if isinstance(ram_st.get("occ_k"), torch.Tensor):
        ram_st["occ_k"].copy_((o0_c + u1 + u2).clamp(0.0, 1.0))
    if isinstance(ram_st.get("S0_V"), torch.Tensor):
        ram_st["S0_V"].copy_(m1_s0 + m2_s0)
    if isinstance(ram_st.get("S0_occ"), torch.Tensor):
        ram_st["S0_occ"].copy_((o1_s0 + o2_s0).clamp(0.0, 1.0))
    if isinstance(ram_st.get("S0_valid"), torch.Tensor):
        ram_st["S0_valid"].copy_((d1 + d2).clamp(0.0, 1.0))
    if isinstance(ram_st.get("S1_V"), torch.Tensor):
        ram_st["S1_V"].copy_(m2_s1)
    if isinstance(ram_st.get("S1_occ"), torch.Tensor):
        ram_st["S1_occ"].copy_(o2_s1.clamp(0.0, 1.0))
    if isinstance(ram_st.get("S1_valid"), torch.Tensor):
        ram_st["S1_valid"].copy_(d2.clamp(0.0, 1.0))


def _clear_ram_dict(ram_st: dict[str, Any]) -> int:
    zeroed = 0
    for k in (*ALL_RAM_STATE_KEYS, "K_addr", "K_tag", "occ_k", "V0", "V1", "V2", "M0", "M1", "M2", "M0_c", "M1_s0", "M1_c", "M2_s1", "M2_s0", "M2_c", "O0_c", "O1_s0", "O1_c", "O2_s1", "O2_s0", "O2_c", "d1", "d2"):
        v = ram_st.get(k)
        if isinstance(v, torch.Tensor):
            v.zero_()
            zeroed += 1
    d0_t = ram_st.get("d0")
    if isinstance(d0_t, torch.Tensor):
        d0_t.fill_(1.0)
        zeroed += 1
    d_t = ram_st.get("depth")
    if isinstance(d_t, torch.Tensor):
        d_t.zero_()
        d_t[:, 0] = 1.0
        zeroed += 1
    return zeroed


def _hash_kolmo_recompute_views_inplace(ram_st: dict[str, Any]) -> None:
    if not ("M0_c" in ram_st and "d0" in ram_st and "O0_c" not in ram_st):
        return
    m0_c, m1_s0, m1_c = ram_st["M0_c"], ram_st["M1_s0"], ram_st["M1_c"]
    m2_s1, m2_s0, m2_c = ram_st["M2_s1"], ram_st["M2_s0"], ram_st["M2_c"]
    if m0_c.ndim == 5:
        bsz, n_h, n_b, dk, dm = m0_c.shape
        v_live = (m0_c + m1_c + m2_c).permute(0, 2, 1, 3, 4).reshape(bsz, n_b, n_h * dk * dm)
        s0_v = (m1_s0 + m2_s0).permute(0, 2, 1, 3, 4).reshape(bsz, n_b, n_h * dk * dm)
        s1_v = m2_s1.permute(0, 2, 1, 3, 4).reshape(bsz, n_b, n_h * dk * dm)
    else:
        bsz, n_h, n_b, dm = m0_c.shape
        v_live = (m0_c + m1_c + m2_c).permute(0, 2, 1, 3).reshape(bsz, n_b, n_h * dm)
        s0_v = (m1_s0 + m2_s0).permute(0, 2, 1, 3).reshape(bsz, n_b, n_h * dm)
        s1_v = m2_s1.permute(0, 2, 1, 3).reshape(bsz, n_b, n_h * dm)
    if isinstance(ram_st.get("V"), torch.Tensor):
        ram_st["V"].copy_(v_live)
    if isinstance(ram_st.get("S0_V"), torch.Tensor):
        ram_st["S0_V"].copy_(s0_v)
    if isinstance(ram_st.get("S1_V"), torch.Tensor):
        ram_st["S1_V"].copy_(s1_v)
    if isinstance(ram_st.get("occ"), torch.Tensor):
        ram_st["occ"].copy_((v_live.norm(dim=-1) > 1e-4).to(v_live.dtype))
    if isinstance(ram_st.get("S0_valid"), torch.Tensor):
        ram_st["S0_valid"].copy_((ram_st["d1"] + ram_st["d2"]).view(bsz, 1).clamp(0.0, 1.0))
    if isinstance(ram_st.get("S1_valid"), torch.Tensor):
        ram_st["S1_valid"].copy_(ram_st["d2"].view(bsz, 1).clamp(0.0, 1.0))


def _corrupt_saved_ram_dict(ram_st: dict[str, Any]) -> int:
    if "M0_c" in ram_st and "d0" in ram_st and "O0_c" not in ram_st:
        zeroed = 0
        for k in ("M1_s0", "M2_s1", "M2_s0"):
            v = ram_st.get(k)
            if isinstance(v, torch.Tensor):
                v.zero_()
                zeroed += 1
        _hash_kolmo_recompute_views_inplace(ram_st)
        return zeroed
    if "M0_c" in ram_st and "O0_c" in ram_st and "d0" in ram_st:
        zeroed = 0
        for k in ("M1_s0", "O1_s0", "M2_s1", "O2_s1", "M2_s0", "O2_s0"):
            v = ram_st.get(k)
            if isinstance(v, torch.Tensor):
                v.zero_()
                zeroed += 1
        _kolmo_recompute_views_inplace(ram_st)
        return zeroed
    if "depth" in ram_st and "V0" in ram_st and "M0" in ram_st:
        v0, v1, v2 = ram_st["V0"], ram_st["V1"], ram_st["V2"]
        m0, m1, m2 = ram_st["M0"], ram_st["M1"], ram_st["M2"]
        d = ram_st["depth"]
        p0, eff0 = m0, v0
        p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
        eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
        p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
        eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1
        m_d1 = d[:, 1] > 0.5
        m_d2 = d[:, 2] > 0.5
        zeroed = 0
        if bool(m_d1.any().item()):
            v1[m_d1] = eff1[m_d1]
            m1[m_d1] = p1[m_d1]
            v0[m_d1] = 0.0
            m0[m_d1] = 0.0
            zeroed += 2
        if bool(m_d2.any().item()):
            v2[m_d2] = eff2[m_d2]
            m2[m_d2] = p2[m_d2]
            v0[m_d2] = 0.0
            m0[m_d2] = 0.0
            v1[m_d2] = 0.0
            m1[m_d2] = 0.0
            zeroed += 4
        _cow_recompute_views_inplace(ram_st)
        return zeroed
    zeroed = 0
    for k in SAVED_RAM_KEYS:
        v = ram_st.get(k)
        if isinstance(v, torch.Tensor):
            v.zero_()
            zeroed += 1
    return zeroed


def _permute_v_by_occ(v_t: torch.Tensor, occ_t: torch.Tensor) -> tuple[torch.Tensor, int, list[bool]]:
    out = v_t.clone()
    bsz, ns, _ = out.shape
    touched_mask = [False] * bsz
    if ns < 2:
        return out, 0, touched_mask
    n_perm = 0
    for bi in range(bsz):
        occ_b = occ_t[bi]
        idx = (occ_b > 0.5).nonzero(as_tuple=False).flatten()
        if idx.numel() < 2:
            if float(occ_b.max().item()) > 0.0 or float(out[bi].abs().max().item()) > 0.0:
                idx = torch.topk(occ_b, k=2, largest=True, sorted=True).indices
            else:
                continue
        rolled = torch.roll(idx, shifts=1, dims=0)
        out[bi, idx] = v_t[bi, rolled]
        n_perm += int(idx.numel())
        touched_mask[bi] = True
    return out, n_perm, touched_mask


def _permute_ram_dict_items(ram_st: dict[str, Any]) -> tuple[int, list[bool]]:
    if "M0_c" in ram_st and "d0" in ram_st and "O0_c" not in ram_st:
        m0_c = ram_st["M0_c"]
        if m0_c.ndim == 5:
            bsz, n_h, n_b, dk, dm = m0_c.shape
            v_live = (ram_st["M0_c"] + ram_st["M1_c"] + ram_st["M2_c"]).permute(0, 2, 1, 3, 4).reshape(bsz, n_b, n_h * dk * dm)
        else:
            bsz, n_h, n_b, dm = m0_c.shape
            v_live = (ram_st["M0_c"] + ram_st["M1_c"] + ram_st["M2_c"]).permute(0, 2, 1, 3).reshape(bsz, n_b, n_h * dm)
        occ_b_all = v_live.norm(dim=-1)
        total = 0
        touched = [False] * bsz
        for bi in range(bsz):
            idx = (occ_b_all[bi] > 1e-4).nonzero(as_tuple=False).flatten()
            if idx.numel() < 2:
                continue
            rolled = torch.roll(idx, shifts=1, dims=0)
            for mk in ("M0_c", "M1_s0", "M1_c", "M2_s1", "M2_s0", "M2_c"):
                mt = ram_st.get(mk)
                if isinstance(mt, torch.Tensor):
                    mt[bi, :, idx] = mt[bi, :, rolled].clone()
            total += int(idx.numel())
            touched[bi] = True
        _hash_kolmo_recompute_views_inplace(ram_st)
        return total, touched
    if "M0_c" in ram_st and "O0_c" in ram_st and "d0" in ram_st:
        total = 0
        mask: list[bool] | None = None
        for vk, ok in (("M0_c", "O0_c"), ("M1_s0", "O1_s0"), ("M1_c", "O1_c"), ("M2_s1", "O2_s1"), ("M2_s0", "O2_s0"), ("M2_c", "O2_c")):
            vt = ram_st.get(vk)
            ot = ram_st.get(ok)
            if isinstance(vt, torch.Tensor) and isinstance(ot, torch.Tensor):
                new_v, cnt, m_bi = _permute_v_by_occ(vt, ot)
                vt.copy_(new_v)
                total += cnt
                mask = list(m_bi) if mask is None else [a or b for a, b in zip(mask, m_bi)]
        _kolmo_recompute_views_inplace(ram_st)
        return total, (mask if mask is not None else [])
    if "depth" in ram_st and "V0" in ram_st and "M0" in ram_st:
        total = 0
        mask: list[bool] | None = None
        for vk, ok in (("V0", "M0"), ("V1", "M1"), ("V2", "M2")):
            vt = ram_st.get(vk)
            ot = ram_st.get(ok)
            if isinstance(vt, torch.Tensor) and isinstance(ot, torch.Tensor):
                new_v, cnt, m_bi = _permute_v_by_occ(vt, ot)
                vt.copy_(new_v)
                total += cnt
                mask = list(m_bi) if mask is None else [a or b for a, b in zip(mask, m_bi)]
        _cow_recompute_views_inplace(ram_st)
        return total, (mask if mask is not None else [])
    total = 0
    mask = None
    for vk, ok in (("V", "occ"), ("S0_V", "S0_occ"), ("S1_V", "S1_occ")):
        vt = ram_st.get(vk)
        ot = ram_st.get(ok)
        if isinstance(vt, torch.Tensor) and isinstance(ot, torch.Tensor):
            new_v, cnt, m_bi = _permute_v_by_occ(vt, ot)
            vt.copy_(new_v)
            total += cnt
            if mask is None:
                mask = list(m_bi)
            else:
                mask = [a or b for a, b in zip(mask, m_bi)]
    return total, (mask if mask is not None else [])


def _permute_ram_dict(ram_st: dict[str, Any]) -> int:
    total, _ = _permute_ram_dict_items(ram_st)
    return total


def _apply_ram_intervention_items_inplace(rec_state: Any, mode: str, bsz: int) -> tuple[int, int]:
    if mode == "normal" or not isinstance(rec_state, dict):
        return 0, 0
    touched = 0
    item_mask = [False] * max(0, int(bsz))
    for key in ("ram", "ram_cache"):
        ram_st = rec_state.get(key)
        if not isinstance(ram_st, dict):
            continue
        if mode == "clear_every_16":
            c = _clear_ram_dict(ram_st)
            touched += c
            if c > 0:
                item_mask = [True] * len(item_mask)
        elif mode == "permute_occupied_payloads":
            c, m_bi = _permute_ram_dict_items(ram_st)
            touched += c
            for bi in range(min(len(item_mask), len(m_bi))):
                item_mask[bi] = item_mask[bi] or m_bi[bi]
        elif mode == "corrupt_saved_frames_only":
            c = _corrupt_saved_ram_dict(ram_st)
            touched += c
            if c > 0:
                item_mask = [True] * len(item_mask)
        else:
            raise ValueError(f"Unknown intervention mode: {mode}")
    return touched, sum(int(x) for x in item_mask)


def apply_ram_intervention_inplace(rec_state: Any, mode: str) -> int:
    touched, _ = _apply_ram_intervention_items_inplace(rec_state, mode, 1)
    return touched


class InterventionModelWrapper(nn.Module):
    def __init__(self, mod: Any, base_model: nn.Module, mode: str, *, period: int = 16) -> None:
        super().__init__()
        assert mode in INTERVENTION_NAMES
        self._mod = mod
        self.base_model = base_model
        self.mode = mode
        self.period = int(period)
        self.boundary_events = 0
        self.entry_events = 0

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def _run_chunked(
        self,
        ids: torch.Tensor,
        *,
        rec_state: dict[str, Any] | None,
        wipe_ram: bool,
        temp: float,
        use_cache: bool,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        b, t = ids.shape
        r_cur = self._mod._clone_rec_state(rec_state) if rec_state is not None else None
        tok_pos = int(r_cur.get("_iv_tok_pos", 0)) if isinstance(r_cur, dict) else 0

        if r_cur is not None and t > 1 and self.mode in ("permute_occupied_payloads", "corrupt_saved_frames_only"):
            _, n_entry = _apply_ram_intervention_items_inplace(r_cur, self.mode, int(b))
            if n_entry > 0:
                self.entry_events += n_entry

        if r_cur is not None and isinstance(r_cur, dict):
            r_call = {k: v for k, v in r_cur.items() if k != "_iv_tok_pos"}
        else:
            r_call = r_cur

        lg_parts: list[torch.Tensor] = []
        last_ram_st: Any = None
        last_tr: dict[str, Any] = {}
        pos = 0
        while pos < t:
            rem_to_boundary = self.period - (tok_pos % self.period)
            step_len = min(t - pos, rem_to_boundary)
            chunk = ids[:, pos : pos + step_len]
            lg_c, st_c, tr_c = self.base_model(
                chunk,
                rec_state=r_call,
                wipe_ram=wipe_ram,
                use_cache=True,
                temp=temp,
            )
            lg_parts.append(lg_c)
            last_ram_st = st_c
            last_tr = dict(tr_c)
            r_call = tr_c.get("rec_state")
            pos += step_len
            tok_pos += step_len
            if tok_pos % self.period == 0 and isinstance(r_call, dict):
                _, n_bound = _apply_ram_intervention_items_inplace(r_call, self.mode, int(b))
                if n_bound > 0:
                    self.boundary_events += n_bound

        lg_all = torch.cat(lg_parts, dim=1) if len(lg_parts) > 1 else lg_parts[0]
        if use_cache and isinstance(r_call, dict):
            r_out = dict(r_call)
            r_out["_iv_tok_pos"] = tok_pos
            last_tr["rec_state"] = r_out
        else:
            last_tr.pop("rec_state", None)
        return lg_all, last_ram_st, last_tr

    def forward(
        self,
        ids: torch.Tensor,
        *,
        state: Any = None,
        rec_state: dict[str, Any] | None = None,
        wipe_ram: bool = False,
        temp: float = 0.1,
        use_cache: bool = False,
        trace: bool = False,
        sp_temp: float | None = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if self.mode == "normal":
            return self.base_model(
                ids,
                state=state,
                rec_state=rec_state,
                wipe_ram=wipe_ram,
                temp=temp,
                use_cache=use_cache,
                trace=trace,
                sp_temp=sp_temp,
            )
        assert state is None and not trace
        return self._run_chunked(
            ids,
            rec_state=rec_state,
            wipe_ram=wipe_ram,
            temp=temp,
            use_cache=use_cache,
        )


def load_model_from_ckpt_any(
    mod: Any,
    ckpt_path: Path,
    *,
    size_hint: str = "15m",
    ram_key_mode_override: str = "auto",
) -> tuple[Any, dict[str, Any]]:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(raw, Mapping):
        if "state_dict" in raw and isinstance(raw["state_dict"], Mapping):
            sd = raw["state_dict"]
        elif "model_state_dict" in raw and isinstance(raw["model_state_dict"], Mapping):
            sd = raw["model_state_dict"]
        elif "model" in raw and isinstance(raw["model"], Mapping):
            sd = raw["model"]
        else:
            sd = raw
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw).__name__}")
    assert isinstance(sd, Mapping)
    vocab_size, d = int(sd["emb.weight"].shape[0]), int(sd["emb.weight"].shape[1])
    block_idxs = sorted({int(k.split(".")[1]) for k in sd.keys() if k.startswith("blocks.") and k.split(".")[1].isdigit()})
    nl = max(block_idxs) + 1
    ab_rows = [int(sd[k].shape[0]) for k in sd.keys() if k.endswith(".mixer.ab.weight")]
    qkv_max = max((int(sd[k].shape[0]) for k in sd.keys() if k.endswith(".mixer.qkv.weight")), default=0)
    _, _, nh_p, w, dm_p = mod.size_preset(size_hint)
    max_ab = max(ab_rows) if ab_rows else 0
    nh = (max_ab // 2) if max_ab > 0 else (qkv_max // (3 * (d // nh_p)) if qkv_max > 0 else nh_p)

    has_ram = any(k.startswith("ram.") for k in sd.keys())
    has_sp = any(k in sd for k in ("ram.sp.weight", "ram.sp_bi1.weight", "ram.sp_tok.weight", "ram.sp_push.weight", "ram.op_proj.weight", "ram.sp_proto"))
    has_deltastack = any(f"blocks.{i}.mixer.action_proj.weight" in sd for i in block_idxs)
    if has_deltastack and "blocks.0.mixer.b_proj.weight" in sd:
        nh = int(sd["blocks.0.mixer.b_proj.weight"].shape[0])
    reduced_layers = [
        i
        for i in block_idxs
        if f"blocks.{i}.mixer.ab.weight" in sd and int(sd[f"blocks.{i}.mixer.ab.weight"].shape[0]) < max_ab
    ]
    ffn_only_layers = [
        i
        for i in block_idxs
        if not any(
            k.startswith(f"blocks.{i}.mixer.") or k.startswith(f"blocks.{i}.attn.") or k == f"blocks.{i}.qkv.weight"
            for k in sd
        )
    ]
    has_headsub = has_ram and len(reduced_layers) > 0
    has_sub = has_ram and len(ffn_only_layers) > 0
    has_headred = (not has_ram) and len(reduced_layers) > 0
    has_red = (not has_ram) and len(ffn_only_layers) > 0
    has_global = any(f"blocks.{i}.attn.qkv.weight" in sd for i in block_idxs)
    has_causal = any(f"blocks.{i}.qkv.weight" in sd for i in block_idxs)

    raw_arm = raw.get("arm") if isinstance(raw, Mapping) else None
    if isinstance(raw_arm, str) and raw_arm in mod.VALID_ARMS:
        arm_name = raw_arm
    elif has_causal:
        arm_name = "SWA-Savepoint" if has_ram else ("RoPE-FullFormer" if "blocks.0.q_conv.weight" in sd else "SWA-Baseline")
    elif has_ram:
        if has_headsub:
            arm_name = "DeltaNet-Savepoint-HeadSub" if has_sp else "DeltaNet-FlatRAM"
        elif has_sub:
            arm_name = "DeltaNet-Savepoint-Sub" if has_sp else "DeltaNet-FlatRAM"
        else:
            arm_name = "DeltaNet-Savepoint" if has_sp else "DeltaNet-FlatRAM"
    elif has_headred:
        arm_name = "DeltaNet-HeadReduced"
    elif has_red:
        arm_name = "DeltaNet-Reduced"
    elif has_deltastack:
        arm_name = "DeltaStack"
    elif has_global:
        arm_name = "RoPE-FullFormer"
    else:
        arm_name = "DeltaNet-0Global"

    if isinstance(raw, Mapping) and raw.get("window") is not None:
        w = int(raw["window"])
    raw_rl = raw.get("ram_layer_idx") if isinstance(raw, Mapping) else None
    ram_layer_idx = (
        int(raw_rl)
        if raw_rl is not None
        else (reduced_layers[0] if reduced_layers else (ffn_only_layers[0] if ffn_only_layers else -1))
    )

    ram_hash_kolmo = bool(("ram.codebook" in sd) or (raw.get("ram_hash_kolmo", False) if isinstance(raw, Mapping) else False))
    ram_hash_sp_linear = bool(
        (ram_hash_kolmo and ("ram.sp.weight" in sd) and int(sd["ram.sp.weight"].shape[0]) == 3)
        or (raw.get("ram_hash_sp_linear", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_tied_tx = bool(
        (ram_hash_kolmo and ("ram.wg.weight" in sd) and int(sd["ram.wg.weight"].shape[0]) in (2, 3))
        or (raw.get("ram_hash_tied_tx", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_local_wg = bool(
        (ram_hash_kolmo and ("ram.wg_tx_local.weight" in sd))
        or (raw.get("ram_hash_local_wg", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_residual_tx = bool(
        (ram_hash_kolmo and ("ram.ram_alpha_cache" in sd))
        or (raw.get("ram_hash_residual_tx", False) if isinstance(raw, Mapping) else False)
    )
    hk_nb = int(sd["ram.codebook"].shape[1]) if ("ram.codebook" in sd) else 128
    hk_dk = int(sd["ram.codebook"].shape[-1]) if ("ram.codebook" in sd) else 64
    hk_sp_dk = max(64, hk_dk)
    ram_hash_matrix_delta = bool(
        (ram_hash_kolmo and ("ram._matrix_delta_marker" in sd))
        or (raw.get("ram_hash_matrix_delta", False) if isinstance(raw, Mapping) else False)
    )
    sp_in_w = int(sd["ram.sp.weight"].shape[1]) if ("ram.sp.weight" in sd) else -1
    wg_loc_in_w = int(sd["ram.wg_tx_local.weight"].shape[1]) if ("ram.wg_tx_local.weight" in sd) else -1
    ram_hash_iso_gates = bool(
        (ram_hash_kolmo and sp_in_w in (2 * hk_sp_dk, 3 * hk_sp_dk, 4 * hk_sp_dk) and (sp_in_w != 4 * d))
        or (ram_hash_kolmo and wg_loc_in_w == 4 * hk_sp_dk and (4 * hk_sp_dk != 4 * d))
        or (raw.get("ram_hash_iso_gates", False) if isinstance(raw, Mapping) else False)
    )
    if ram_hash_iso_gates and hk_sp_dk > 0 and sp_in_w in (2 * hk_sp_dk, 3 * hk_sp_dk, 4 * hk_sp_dk):
        ram_hash_iso_sp_lags = int(sp_in_w // hk_sp_dk)
    else:
        ram_hash_iso_sp_lags = 3
    ram_hash_iso_wg = bool(
        (ram_hash_iso_gates and wg_loc_in_w == 4 * hk_sp_dk and (4 * hk_sp_dk != 4 * d))
        or (raw.get("ram_hash_iso_wg", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_auth_veto = bool(
        (ram_hash_kolmo and ("ram.sp_auth.weight" in sd))
        or (raw.get("ram_hash_auth_veto", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_semantic_ctrl = bool(
        (ram_hash_kolmo and ("ram.sp_sem_conv.weight" in sd))
        or (raw.get("ram_hash_semantic_ctrl", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_ctx_keys = bool(
        (ram_hash_kolmo and ("ram.ctx_key_proj.weight" in sd))
        or (raw.get("ram_hash_ctx_keys", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_ctx_sp = bool(
        (not ram_hash_semantic_ctrl)
        and (
            (ram_hash_kolmo and (("ram.sp_bi1.weight" in sd) or ("ram.sp_tok.weight" in sd)))
            or (raw.get("ram_hash_ctx_sp", False) if isinstance(raw, Mapping) else False)
        )
    )
    uses_auth_sp = bool(ram_hash_ctx_sp or ram_hash_semantic_ctrl)
    ram_hash_auth_maxpool = bool(
        (uses_auth_sp and ("ram.sp_auth_w" in sd))
        or (raw.get("ram_hash_auth_maxpool", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_ste_hard_sp = bool(
        (uses_auth_sp and ("ram._ste_hard_sp_marker" in sd))
        or (raw.get("ram_hash_ste_hard_sp", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_sharp_wg = bool(
        (ram_hash_local_wg and ("ram.wg_tx_log_scale" in sd))
        or (raw.get("ram_hash_sharp_wg", False) if isinstance(raw, Mapping) else False)
    )
    if ram_hash_auth_maxpool:
        ram_hash_auth_win = 1
        ram_hash_auth_out_ch = 1
    elif uses_auth_sp and ("ram.sp_auth_proj.weight" in sd) and ("ram.sp_auth_mlp.0.weight" in sd):
        ram_hash_auth_win = int(sd["ram.sp_auth_mlp.0.weight"].shape[1]) // max(1, int(sd["ram.sp_auth_proj.weight"].shape[0]))
        ram_hash_auth_out_ch = 1
    elif uses_auth_sp and ("ram.sp_auth_mlp.2.weight" in sd):
        ram_hash_auth_win = 1
        ram_hash_auth_out_ch = int(sd["ram.sp_auth_mlp.2.weight"].shape[0])
    else:
        ram_hash_auth_win = int(raw.get("ram_hash_auth_win", 5)) if isinstance(raw, Mapping) else 5
        ram_hash_auth_out_ch = 1
    ff_short_conv = bool(
        ("blocks.0.q_conv.weight" in sd)
        or (raw.get("ff_short_conv", False) if isinstance(raw, Mapping) else False)
    )
    ram_hash_write_lags: tuple[int, ...] | None = (
        tuple(int(x) + 1 for x in sd["ram.write_lag_idx"].tolist())
        if (ram_hash_kolmo and ("ram.write_lag_idx" in sd))
        else None
    )
    hk_dm = min(32, max(8, d // 4))
    ram_hash_stack_free_heads: int | None = (
        int(sd["ram.wg.weight"].shape[0]) - 1
        if (ram_hash_kolmo and ram_hash_tied_tx and ("ram.wg.weight" in sd) and int(sd["ram.wg.weight"].shape[0]) in (2, 3))
        else None
    )
    n_sf_det = 2 if (ram_hash_tied_tx and ram_hash_stack_free_heads is None) else (ram_hash_stack_free_heads or 1)
    ram_hash_shared_tx_payload: bool | None = (
        bool(int(sd["ram.vp.weight"].shape[0]) == (n_sf_det + 1) * hk_dm)
        if (ram_hash_kolmo and ("ram.vp.weight" in sd))
        else None
    )
    dm = dm_p if ram_hash_kolmo else (int(sd["ram.vp.weight"].shape[0]) if "ram.vp.weight" in sd else dm_p)
    ns = int(sd["ram.prior"].shape[0]) if "ram.prior" in sd else 16
    ram_ctx_value = "ram.vp_h.weight" in sd
    ram_dual_head = any(k.startswith("ram_cache.") for k in sd.keys())
    ram_hybrid_key = "ram.kp_h.weight" in sd
    ram_key_basis = "hash" if "key_emb" not in sd else "ortho"
    ram_proto_op = "ram.op_proj.weight" in sd
    ram_decoupled_push = "ram.sp_push.weight" in sd
    ram_stack_status_feedback = "ram.depth_proj.weight" in sd
    ram_wg_tau1 = bool(raw.get("ram_wg_tau1", False)) if isinstance(raw, Mapping) else False
    ram_freeze_payload = bool(raw.get("ram_freeze_payload", False)) if isinstance(raw, Mapping) else False
    ram_ortho_copy_init = bool(raw.get("ram_ortho_copy_init", False)) if isinstance(raw, Mapping) else False
    ram_entmax_cones = bool(("ram.wg_proto" in sd and sd["ram.wg_proto"].ndim == 2) or (raw.get("ram_entmax_cones", False) if isinstance(raw, Mapping) else False))
    ram_cone_gates = bool(("ram.wg_proto" in sd and sd["ram.wg_proto"].ndim == 1) or (raw.get("ram_cone_gates", False) if isinstance(raw, Mapping) else False))
    ram_sp_homotopy_delay = float(raw.get("ram_sp_homotopy_delay", 0.0)) if isinstance(raw, Mapping) else 0.0
    ram_sp_warm_hold = float(raw.get("ram_sp_warm_hold", 0.0)) if isinstance(raw, Mapping) else 0.0
    ram_sp_soft_hold_logit = float(raw.get("ram_sp_soft_hold_logit", 0.0)) if isinstance(raw, Mapping) else 0.0
    ram_sp_hold_cones = bool(("ram.sp_hold_proto" in sd) or (raw.get("ram_sp_hold_cones", False) if isinstance(raw, Mapping) else False))
    ram_v_write_ema = bool(("ram.v_write_ema" in sd) or (raw.get("ram_v_write_ema", False) if isinstance(raw, Mapping) else False))
    ram_clamp_input_grad = float(raw.get("ram_clamp_input_grad", 0.0)) if isinstance(raw, Mapping) else 0.0
    ram_sp_lam_cap = float(raw.get("ram_sp_lam_cap", 1.0)) if isinstance(raw, Mapping) else 1.0
    ram_sw_dku_scale = float(raw.get("ram_sw_dku_scale", 0.0)) if isinstance(raw, Mapping) else 0.0
    ram_cow_overlay = bool(raw.get("ram_cow_overlay", False)) if isinstance(raw, Mapping) else False
    ram_kolmogorov_4t = bool(raw.get("ram_kolmogorov_4t", False)) if isinstance(raw, Mapping) else False
    ram_sp_hold_softplus = bool(raw.get("ram_sp_hold_softplus", False)) if isinstance(raw, Mapping) else False
    ram_wg_scale_start = float(raw.get("ram_wg_scale_start", 6.0)) if isinstance(raw, Mapping) else 6.0
    ram_wg_scale_end = float(raw.get("ram_wg_scale_end", 6.0)) if isinstance(raw, Mapping) else 6.0
    ram_wg_m_start = float(raw.get("ram_wg_m_start", 0.15)) if isinstance(raw, Mapping) else 0.15
    ram_wg_lam_cap = float(raw.get("ram_wg_lam_cap", 1.0)) if isinstance(raw, Mapping) else 1.0
    ram_wg_noisy_or = bool(raw.get("ram_wg_noisy_or", False)) if isinstance(raw, Mapping) else False
    ram_sp_scale = float(raw.get("ram_sp_scale", 6.0)) if isinstance(raw, Mapping) else 6.0
    ram_sp_m_start = float(raw.get("ram_sp_m_start", 0.20)) if isinstance(raw, Mapping) else 0.20
    ram_sp_soft_cmd_scale = float(raw.get("ram_sp_soft_cmd_scale", 6.0)) if isinstance(raw, Mapping) else 6.0
    ram_occ_weighted_read = bool(raw.get("ram_occ_weighted_read", False)) if isinstance(raw, Mapping) else False
    ram_st_hard_cones = bool(raw.get("ram_st_hard_cones", False)) if isinstance(raw, Mapping) else False
    ram_pure_entmax_gates = bool(raw.get("ram_pure_entmax_gates", False)) if isinstance(raw, Mapping) else False
    raw_ai = raw.get("ram_alpha_init") if isinstance(raw, Mapping) else None
    ram_alpha_init = None if raw_ai is None else float(raw_ai)
    has_out_norm = any(k.endswith("ram.out_norm.weight") for k in sd)
    ckpt_rhit = raw.get("ram_rhit_gate") if isinstance(raw, Mapping) else None
    ram_rhit_gate = bool(ckpt_rhit) if isinstance(ckpt_rhit, bool) else bool(has_ram and (not has_out_norm))
    ram_rhit_use_out_norm = bool(has_out_norm) if ram_rhit_gate else True

    ckpt_km = raw.get("ram_key_mode") if isinstance(raw, Mapping) else None
    if ram_key_mode_override != "auto":
        ram_key_mode = str(ram_key_mode_override)
    elif isinstance(ckpt_km, str) and ckpt_km in ("sym4tap", "conv4", "ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias", "sym3past", "addr_latch"):
        ram_key_mode = ckpt_km
    elif "ram.conv_k_logits" in sd:
        ram_key_mode = "conv4"
    elif "ram.latch_proto" in sd or ("ram.wg.weight" in sd and int(sd["ram.wg.weight"].shape[0]) == 3):
        ram_key_mode = "addr_latch"
    elif has_ram and "ram.tap_r_gate.weight" not in sd:
        ram_key_mode = "ca49_past3" if ("ram.tap_w_gate.weight" in sd and int(sd["ram.tap_w_gate.weight"].shape[0]) == 3) else "ca49_rec"
    elif has_ram and "ram.tap_w_gate.weight" in sd and int(sd["ram.tap_w_gate.weight"].shape[0]) == 3:
        ram_key_mode = "sym3past"
    else:
        ram_key_mode = "sym4tap"

    m = mod.RealBPE125MStateFormerLM(
        vocab_size,
        arm_name,
        d=d,
        nl=nl,
        nh=nh,
        w=w,
        ns=ns,
        dm=dm,
        train_topk=0,
        triton_scan="off",
        ram_key_basis=ram_key_basis,
        ram_ctx_value=ram_ctx_value,
        ram_dual_head=ram_dual_head,
        ram_layer_idx=ram_layer_idx,
        ram_hybrid_key=ram_hybrid_key,
        ram_decoupled_push=ram_decoupled_push,
        ram_proto_op=ram_proto_op,
        ram_key_mode=ram_key_mode,
        ram_stack_status_feedback=ram_stack_status_feedback,
        ram_wg_tau1=ram_wg_tau1,
        ram_rhit_gate=ram_rhit_gate,
        ram_rhit_use_out_norm=ram_rhit_use_out_norm,
        ram_freeze_payload=ram_freeze_payload,
        ram_ortho_copy_init=ram_ortho_copy_init,
        ram_cone_gates=ram_cone_gates,
        ram_entmax_cones=ram_entmax_cones,
        ram_sp_homotopy_delay=ram_sp_homotopy_delay,
        ram_sp_warm_hold=ram_sp_warm_hold,
        ram_sp_soft_hold_logit=ram_sp_soft_hold_logit,
        ram_sp_hold_cones=ram_sp_hold_cones,
        ram_alpha_init=ram_alpha_init,
        ram_v_write_ema=ram_v_write_ema,
        ram_clamp_input_grad=ram_clamp_input_grad,
        ram_sp_lam_cap=ram_sp_lam_cap,
        ram_sw_dku_scale=ram_sw_dku_scale,
        ram_cow_overlay=ram_cow_overlay,
        ram_kolmogorov_4t=ram_kolmogorov_4t,
        ram_sp_hold_softplus=ram_sp_hold_softplus,
        ram_wg_scale_start=ram_wg_scale_start,
        ram_wg_scale_end=ram_wg_scale_end,
        ram_wg_m_start=ram_wg_m_start,
        ram_wg_lam_cap=ram_wg_lam_cap,
        ram_wg_noisy_or=ram_wg_noisy_or,
        ram_sp_scale=ram_sp_scale,
        ram_sp_m_start=ram_sp_m_start,
        ram_sp_soft_cmd_scale=ram_sp_soft_cmd_scale,
        ram_occ_weighted_read=ram_occ_weighted_read,
        ram_st_hard_cones=ram_st_hard_cones,
        ram_pure_entmax_gates=ram_pure_entmax_gates,
        ram_hash_kolmo=ram_hash_kolmo,
        ram_hash_sp_linear=ram_hash_sp_linear,
        ram_hash_tied_tx=ram_hash_tied_tx,
        ram_hash_local_wg=ram_hash_local_wg,
        ram_hash_shared_tx_payload=ram_hash_shared_tx_payload,
        ram_hash_stack_free_heads=ram_hash_stack_free_heads,
        ram_hash_residual_tx=ram_hash_residual_tx,
        ram_hash_iso_gates=ram_hash_iso_gates,
        ram_hash_iso_sp_lags=ram_hash_iso_sp_lags,
        ram_hash_iso_wg=ram_hash_iso_wg,
        ram_hash_auth_veto=ram_hash_auth_veto,
        ram_hash_ctx_sp=ram_hash_ctx_sp,
        ram_hash_semantic_ctrl=ram_hash_semantic_ctrl,
        ram_hash_ctx_keys=ram_hash_ctx_keys,
        ram_hash_auth_win=ram_hash_auth_win,
        ram_hash_auth_maxpool=ram_hash_auth_maxpool,
        ram_hash_ste_hard_sp=ram_hash_ste_hard_sp,
        ram_hash_sharp_wg=ram_hash_sharp_wg,
        ram_hash_auth_out_ch=ram_hash_auth_out_ch,
        ram_hash_matrix_delta=ram_hash_matrix_delta,
        ram_hash_n_buckets=hk_nb,
        ram_hash_d_key=hk_dk,
        ram_hash_write_lags=ram_hash_write_lags,
        ff_short_conv=ff_short_conv,
    )
    m.load_state_dict(sd, strict=True)
    m.eval()
    m.set_cone_prog(1.0)
    raw_git_sha = (raw.get("git_sha") or raw.get("git_head")) if isinstance(raw, Mapping) else None
    ckpt_git_sha = (
        str(raw_git_sha).strip()
        if isinstance(raw_git_sha, str) and str(raw_git_sha).strip() and str(raw_git_sha).strip() != "unknown"
        else None
    )
    meta = {
        "arm_name": arm_name,
        "ckpt_file": ckpt_path.name,
        "ckpt_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "git_sha": ckpt_git_sha,
        "vocab_size": vocab_size,
        "d": d,
        "nl": nl,
        "nh": nh,
        "w": w,
        "ns": ns,
        "dm": dm,
        "ram_key_basis": ram_key_basis,
        "ram_key_mode": ram_key_mode,
        "ram_ctx_value": ram_ctx_value,
        "ram_dual_head": ram_dual_head,
        "ram_hybrid_key": ram_hybrid_key,
        "ram_proto_op": ram_proto_op,
        "ram_decoupled_push": ram_decoupled_push,
        "ram_stack_status_feedback": ram_stack_status_feedback,
        "ram_wg_tau1": ram_wg_tau1,
        "ram_rhit_gate": ram_rhit_gate,
        "ram_rhit_use_out_norm": ram_rhit_use_out_norm,
        "ram_freeze_payload": ram_freeze_payload,
        "ram_ortho_copy_init": ram_ortho_copy_init,
        "ram_cone_gates": ram_cone_gates,
        "ram_entmax_cones": ram_entmax_cones,
        "ram_sp_homotopy_delay": ram_sp_homotopy_delay,
        "ram_sp_warm_hold": ram_sp_warm_hold,
        "ram_sp_soft_hold_logit": ram_sp_soft_hold_logit,
        "ram_sp_hold_cones": ram_sp_hold_cones,
        "ram_alpha_init": ram_alpha_init,
        "ram_v_write_ema": ram_v_write_ema,
        "ram_clamp_input_grad": ram_clamp_input_grad,
        "ram_sp_lam_cap": ram_sp_lam_cap,
        "ram_sw_dku_scale": ram_sw_dku_scale,
        "ram_cow_overlay": ram_cow_overlay,
        "ram_kolmogorov_4t": ram_kolmogorov_4t,
        "ram_sp_hold_softplus": bool(ram_sp_hold_softplus or ram_cow_overlay or ram_kolmogorov_4t),
        "ram_wg_scale_start": ram_wg_scale_start,
        "ram_wg_scale_end": ram_wg_scale_end,
        "ram_wg_m_start": ram_wg_m_start,
        "ram_wg_lam_cap": ram_wg_lam_cap,
        "ram_wg_noisy_or": ram_wg_noisy_or,
        "ram_sp_scale": ram_sp_scale,
        "ram_sp_m_start": ram_sp_m_start,
        "ram_sp_soft_cmd_scale": ram_sp_soft_cmd_scale,
        "ram_occ_weighted_read": ram_occ_weighted_read,
        "ram_st_hard_cones": ram_st_hard_cones,
        "ram_pure_entmax_gates": ram_pure_entmax_gates,
        "ram_hash_kolmo": ram_hash_kolmo,
        "ram_hash_sp_linear": ram_hash_sp_linear,
        "ram_hash_tied_tx": ram_hash_tied_tx,
        "ram_hash_local_wg": ram_hash_local_wg,
        "ram_hash_residual_tx": ram_hash_residual_tx,
        "ram_hash_iso_gates": ram_hash_iso_gates,
        "ram_hash_iso_sp_lags": (int(ram_hash_iso_sp_lags) if ram_hash_iso_gates else None),
        "ram_hash_iso_wg": bool(ram_hash_iso_wg),
        "ram_hash_auth_veto": bool(ram_hash_auth_veto),
        "ram_hash_ctx_sp": bool(ram_hash_ctx_sp),
        "ram_hash_semantic_ctrl": bool(ram_hash_semantic_ctrl),
        "ram_hash_ctx_keys": bool(ram_hash_ctx_keys),
        "ram_hash_auth_win": int(ram_hash_auth_win),
        "ram_hash_auth_maxpool": bool(ram_hash_auth_maxpool),
        "ram_hash_ste_hard_sp": bool(ram_hash_ste_hard_sp),
        "ram_hash_sharp_wg": bool(ram_hash_sharp_wg),
        "ram_hash_matrix_delta": bool(ram_hash_matrix_delta),
        "ram_hash_n_buckets": (int(hk_nb) if ram_hash_kolmo else None),
        "ram_hash_d_key": (int(hk_dk) if ram_hash_kolmo else None),
        "ram_hash_sp_d_key": (int(hk_sp_dk) if ram_hash_iso_gates else (int(hk_dk) if ram_hash_kolmo else None)),
        "ram_hash_write_lags": (list(ram_hash_write_lags) if ram_hash_write_lags is not None else None),
        "ram_hash_stack_free_heads": ram_hash_stack_free_heads,
        "ram_hash_shared_tx_payload": ram_hash_shared_tx_payload,
        "ff_short_conv": bool(ff_short_conv),
        "ram_layer_idx": int(m.ram_layer_idx),
    }
    return m, meta


def _extract_nonterm_scalars(nt: Mapping[str, Any]) -> dict[str, float | None]:
    complete = _parse_frac(nt.get("paired_2x2_complete_exact"))
    if complete is None:
        complete = _parse_frac(nt.get("paired_complete_history_exact"))
    if complete is None:
        complete = _parse_frac(nt.get("complete_history_exact"))
    live = _parse_frac(nt.get("step1_live_exact"))
    post_rb = _parse_frac(nt.get("branch_rb_s2_exact"))
    if post_rb is None:
        post_rb = _parse_frac(nt.get("step2_post_rb_exact"))
    paired_s2 = _parse_frac(nt.get("paired_2x2_s2_rb_vs_rel_exact"))
    if paired_s2 is None:
        paired_s2 = _parse_frac(nt.get("paired_s2_rb_vs_rel_exact"))
    post_ov = _parse_frac(nt.get("branch_rb_s3_exact"))
    if post_ov is None:
        post_ov = _parse_frac(nt.get("step3_post_ov_exact"))
    k3 = _parse_frac(nt.get("k3_live_rb_live_exact"))
    return {
        "complete": complete,
        "live": live,
        "post_rb": post_rb,
        "paired_s2": paired_s2,
        "post_ov": post_ov,
        "k3": k3,
    }


def _classify_regime(
    normal_nt: Mapping[str, float | None],
    deltas_by_mode: Mapping[str, Mapping[str, float | None]],
) -> dict[str, Any]:
    norm_live = float(normal_nt["live"] or 0.0)
    norm_rb = float(normal_nt["post_rb"] or 0.0)
    norm_comp = float(normal_nt["complete"] or 0.0)
    norm_paired_s2 = normal_nt.get("paired_s2")

    d_rb_corrupt = deltas_by_mode["corrupt_saved_frames_only"]["d_nonterm_post_rb"]
    d_live_perm = deltas_by_mode["permute_occupied_payloads"]["d_nonterm_live"]
    d_live_clr = deltas_by_mode["clear_every_16"]["d_nonterm_live"]
    d_comp_perm = deltas_by_mode["permute_occupied_payloads"]["d_nonterm_complete"]
    d_comp_clr = deltas_by_mode["clear_every_16"]["d_nonterm_complete"]

    exec_live_ok = norm_live >= 0.75 and (
        (d_live_perm is not None and d_live_perm <= -0.25)
        or (d_live_clr is not None and d_live_clr <= -0.25)
    )
    exec_rb_ok = norm_rb >= 0.75 and (d_rb_corrupt is not None and d_rb_corrupt <= -0.25)
    exec_comp_ok = norm_comp >= 0.50 and (
        (d_comp_perm is not None and d_comp_perm <= -0.25)
        or (d_comp_clr is not None and d_comp_clr <= -0.25)
    )
    paired_s2_ok = norm_paired_s2 is None or float(norm_paired_s2) >= 0.75

    max_ppl_hurt = max(
        float(deltas_by_mode[m][k] or 0.0)
        for m in ("clear_every_16", "permute_occupied_payloads")
        for k in ("d_wt_ppl_pct", "d_py_ppl_pct")
    )

    predictive_capability = max_ppl_hurt >= 0.5
    executable_live_capability = exec_live_ok
    executable_full_capability = exec_rb_ok and (exec_live_ok or exec_comp_ok) and paired_s2_ok

    if executable_full_capability:
        regime = "Predictive+Executable-Full" if predictive_capability else "Executable-Full"
    elif executable_live_capability:
        regime = "Predictive+Executable-Live" if predictive_capability else "Executable-Live"
    elif predictive_capability:
        regime = "Predictive"
    else:
        regime = "Inactive"

    return {
        "regime": regime,
        "predictive_capability": predictive_capability,
        "executable_live_capability": executable_live_capability,
        "executable_full_capability": executable_full_capability,
        "executable_live_causal": exec_live_ok,
        "executable_rollback_causal": exec_rb_ok,
        "executable_complete_causal": exec_comp_ok,
        "paired_s2_counterfactual_ok": paired_s2_ok,
        "max_ppl_degradation_pct_under_clear_or_permute": round(max_ppl_hurt, 4),
    }


@torch.no_grad()
def evaluate_4interventions_on_model(
    mod: Any,
    m: nn.Module,
    tok: Any,
    wt_test: Sequence[int],
    py_test: Sequence[int],
    words: Sequence[str],
    dev: torch.device,
    *,
    ppl_tokens: int = 4096,
    ppl_sl: int = 256,
    n_trials: int = 16,
    nonterm_flen: int = 32,
    period: int = 16,
    use_bf16: bool = False,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    m.eval()
    n_chunks = max(1, int(ppl_tokens) // int(ppl_sl))
    by_mode: dict[str, dict[str, Any]] = {}
    scalars_by_mode: dict[str, dict[str, float | None]] = {}

    for mode in INTERVENTION_NAMES:
        t_m0 = time.perf_counter()
        wm = InterventionModelWrapper(mod, m, mode, period=period)
        wt_ppl = mod.eval_ppl(wm, wt_test, dev, sl=int(ppl_sl), n_chunks=n_chunks, wipe=False, use_bf16=use_bf16, eval_batch_size=eval_batch_size)
        py_ppl = mod.eval_ppl(wm, py_test, dev, sl=int(ppl_sl), n_chunks=n_chunks, wipe=False, use_bf16=use_bf16, eval_batch_size=eval_batch_size)
        nt = mod.eval_nonterminal_chains(
            wm,
            tok,
            wt_test,
            dev,
            words,
            int(n_trials),
            flen=int(nonterm_flen),
            use_bf16=use_bf16,
            eval_batch_size=eval_batch_size,
        )
        nt_s = _extract_nonterm_scalars(nt)
        scalars_by_mode[mode] = nt_s
        by_mode[mode] = {
            "elapsed_s": round(time.perf_counter() - t_m0, 3),
            "boundary_events": int(wm.boundary_events),
            "entry_events": int(wm.entry_events),
            "wikitext103_ppl": float(wt_ppl),
            "python_ppl": float(py_ppl),
            "nonterminal_chains": nt,
            "nonterminal_scalars": {k: (round(v, 6) if v is not None else None) for k, v in nt_s.items()},
        }

    norm = by_mode["normal"]
    norm_wt = float(norm["wikitext103_ppl"])
    norm_py = float(norm["python_ppl"])
    norm_s = scalars_by_mode["normal"]

    deltas: dict[str, dict[str, float | None]] = {}
    for mode in INTERVENTION_NAMES:
        if mode == "normal":
            continue
        cur = by_mode[mode]
        cs = scalars_by_mode[mode]

        def _d(k: str) -> float | None:
            if cs[k] is None or norm_s[k] is None:
                return None
            return round(float(cs[k]) - float(norm_s[k]), 6)

        deltas[mode] = {
            "d_wt_ppl_pct": round(100.0 * (float(cur["wikitext103_ppl"]) - norm_wt) / max(1e-9, norm_wt), 4),
            "d_py_ppl_pct": round(100.0 * (float(cur["python_ppl"]) - norm_py) / max(1e-9, norm_py), 4),
            "d_nonterm_complete": _d("complete"),
            "d_nonterm_live": _d("live"),
            "d_nonterm_post_rb": _d("post_rb"),
            "d_nonterm_paired_s2": _d("paired_s2"),
            "d_nonterm_post_ov": _d("post_ov"),
            "d_nonterm_k3": _d("k3"),
        }

    regime_readout = _classify_regime(norm_s, deltas)
    return {
        "ppl_tokens": int(n_chunks * int(ppl_sl)),
        "ppl_sl": int(ppl_sl),
        "ppl_chunks": int(n_chunks),
        "nonterm_trials": int(n_trials),
        "nonterm_flen": int(nonterm_flen),
        "intervention_period": int(period),
        "interventions": by_mode,
        "causal_deltas_vs_normal": deltas,
        "regime_readout": regime_readout,
    }


def _safe_git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_git_sha(cli_git_sha: str = "", ckpt_meta: Mapping[str, Any] | None = None) -> str:
    cli_s = str(cli_git_sha or "").strip()
    if cli_s and cli_s != "unknown":
        return cli_s
    repo_s = _safe_git_head()
    if repo_s and repo_s != "unknown":
        return repo_s
    if isinstance(ckpt_meta, Mapping):
        ck_s = str(ckpt_meta.get("git_sha") or ckpt_meta.get("git_head") or "").strip()
        if ck_s and ck_s != "unknown":
            return ck_s
    return "unknown"


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--size", choices=("tiny", "15m", "50m", "125m"), default="15m")
    ap.add_argument("--ram-key-mode", choices=("auto", "sym4tap", "conv4", "ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias", "sym3past", "addr_latch"), default="auto")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--corpus", choices=("fineweb_code", "local_pilot"), default="local_pilot")
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    ap.add_argument("--ppl-sl", type=int, default=256)
    ap.add_argument("--n-trials", type=int, default=16)
    ap.add_argument("--nonterm-flen", type=int, default=32)
    ap.add_argument("--period", type=int, default=16)
    ap.add_argument("--git-sha", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    mod = _load_main_harness()
    dev = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    m, meta = load_model_from_ckpt_any(mod, ckpt_path, size_hint=args.size, ram_key_mode_override=args.ram_key_mode)
    m = m.to(dev).eval()
    tok = mod.load_bpe_tokenizer("gpt2", allow_smoke_fallback=False)
    seen_words, _ = mod.select_disjoint_single_token_words(tok, 16)
    corpora = mod.load_corpora(tok, smoke=False, train_corpus=args.corpus)
    wt_test = [int(x) for x in corpora["wt_test"]]
    py_test = [int(x) for x in corpora["py_test"]]

    eval_rep = evaluate_4interventions_on_model(
        mod,
        m,
        tok,
        wt_test,
        py_test,
        seen_words,
        dev,
        ppl_tokens=args.ppl_tokens,
        ppl_sl=args.ppl_sl,
        n_trials=args.n_trials,
        nonterm_flen=args.nonterm_flen,
        period=args.period,
    )

    git_head = _resolve_git_sha(args.git_sha, meta)
    report = {
        "schema_version": "memory_regime_4interventions_v1",
        "git_head": git_head,
        "git_sha": git_head,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device_tested": str(dev),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": args.corpus,
        "wt_eval_source": corpora.get("wt_eval_source"),
        "py_eval_source": corpora.get("py_eval_source", "python_stdlib_test_disjoint"),
        "wt_test_sha256": mod._token_ids_sha256(wt_test),
        "py_test_sha256": mod._token_ids_sha256(py_test),
        "model_meta": meta,
        "results": eval_rep,
    }
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")

    rr = eval_rep["regime_readout"]
    iv = eval_rep["interventions"]
    dl = eval_rep["causal_deltas_vs_normal"]
    print(
        f"MEMORY_REGIME_4IV_OK regime={rr['regime']} elapsed={report['elapsed_s']:.2f}s "
        f"normal(wt={iv['normal']['wikitext103_ppl']:.2f},py={iv['normal']['python_ppl']:.2f},"
        f"comp={iv['normal']['nonterminal_scalars']['complete']},live={iv['normal']['nonterminal_scalars']['live']},rb={iv['normal']['nonterminal_scalars']['post_rb']}) "
        f"clr16(d_wt={dl['clear_every_16']['d_wt_ppl_pct']:+.2f}%,d_py={dl['clear_every_16']['d_py_ppl_pct']:+.2f}%,d_comp={dl['clear_every_16']['d_nonterm_complete']}) "
        f"perm(d_wt={dl['permute_occupied_payloads']['d_wt_ppl_pct']:+.2f}%,d_py={dl['permute_occupied_payloads']['d_py_ppl_pct']:+.2f}%,d_comp={dl['permute_occupied_payloads']['d_nonterm_complete']}) "
        f"corrupt_s0(d_rb={dl['corrupt_saved_frames_only']['d_nonterm_post_rb']},d_live={dl['corrupt_saved_frames_only']['d_nonterm_live']})"
    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    mod_loaded = sys.modules.get("sf_125m_6arm_h100_mem4_mod")
    if mod_loaded is not None and getattr(mod_loaded, "_STREAMING_DATASETS_OPENED", False):
        os._exit(0)
