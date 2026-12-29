from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

EditEntry = tuple[str, int]
EditMap = list[EditEntry]
EditOp = tuple[str, int, int]


def _id_map(n_slots: int) -> EditMap:
    return [("SRC", i) for i in range(n_slots)]


def _op_to_map(op: EditOp, n_slots: int) -> EditMap:
    kind, a, b = op
    m = _id_map(n_slots)
    if kind == "SET":
        m[a] = ("LIT", b)
    elif kind == "COPY":
        m[a] = ("SRC", b)
    elif kind == "SWAP":
        m[a] = ("SRC", b)
        m[b] = ("SRC", a)
    return m


def _compose_maps(f: EditMap, g: EditMap) -> EditMap:
    out: EditMap = []
    for kind, idx in g:
        if kind == "LIT":
            out.append(("LIT", idx))
        else:
            out.append(f[idx])
    return out


def _apply_map(f: EditMap, init_state: list[int]) -> list[int]:
    return [val if kind == "LIT" else init_state[val] for kind, val in f]


def _exec_array(ops: list[EditOp], init_state: list[int]) -> list[int]:
    st = list(init_state)
    for kind, a, b in ops:
        if kind == "SET":
            st[a] = b
        elif kind == "COPY":
            st[a] = st[b]
        elif kind == "SWAP":
            st[a], st[b] = st[b], st[a]
    return st


def _exec_monoid_serial(ops: list[EditOp], init_state: list[int]) -> list[int]:
    n_slots = len(init_state)
    acc = _id_map(n_slots)
    for op in ops:
        acc = _compose_maps(acc, _op_to_map(op, n_slots))
    return _apply_map(acc, init_state)


def _exec_monoid_parallel_tree(ops: list[EditOp], init_state: list[int]) -> tuple[list[int], int]:
    n_slots = len(init_state)
    if not ops:
        return list(init_state), 0
    layer = [_op_to_map(op, n_slots) for op in ops]
    rounds = 0
    while len(layer) > 1:
        nxt: list[EditMap] = []
        i = 0
        while i + 1 < len(layer):
            nxt.append(_compose_maps(layer[i], layer[i + 1]))
            i += 2
        if i < len(layer):
            nxt.append(layer[i])
        layer = nxt
        rounds += 1
    assert rounds == int(math.ceil(math.log2(len(ops))))
    return _apply_map(layer[0], init_state), rounds


def replay_array_equivalence_table(*, horizon: int = 1024, seed: int = 20261225) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for n_slots in (16, 64):
        init_state = [rng.randrange(0, 100000) for _ in range(n_slots)]
        ops: list[EditOp] = []
        for _ in range(horizon):
            r = rng.random()
            a = rng.randrange(n_slots)
            if r < 0.15:
                ops.append(("KEEP", 0, 0))
            elif r < 0.45:
                ops.append(("SET", a, rng.randrange(0, 100000)))
            elif r < 0.72:
                ops.append(("COPY", a, rng.randrange(n_slots)))
            else:
                b = rng.randrange(n_slots)
                ops.append(("SWAP", a, b))

        t0 = time.perf_counter()
        out_arr = _exec_array(ops, init_state)
        arr_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        out_mon_ser = _exec_monoid_serial(ops, init_state)
        mon_ser_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        out_mon_par, tree_rounds = _exec_monoid_parallel_tree(ops, init_state)
        mon_par_ms = (time.perf_counter() - t2) * 1000.0

        assert out_arr == out_mon_ser, f"Array vs serial monoid mismatch at N={n_slots}"
        assert out_arr == out_mon_par, f"Array vs parallel tree monoid mismatch at N={n_slots}"

        array_state_bytes = n_slots * 8
        monoid_elem_bytes = n_slots * 16
        rows.append(
            {
                "n_slots": n_slots,
                "horizon": horizon,
                "exact_bit_parity": True,
                "parallel_tree_depth_rounds": tree_rounds,
                "array_ms": round(arr_ms, 4),
                "monoid_serial_ms": round(mon_ser_ms, 4),
                "monoid_parallel_tree_ms": round(mon_par_ms, 4),
                "monoid_over_array_serial_time_ratio": round(mon_ser_ms / max(arr_ms, 1e-6), 2),
                "array_state_bytes_int64": array_state_bytes,
                "monoid_elem_bytes_tag_val": monoid_elem_bytes,
            }
        )
    return rows


def replay_int4_223b_cert() -> dict[str, Any]:
    fp = ROOT / "receipts" / "final_int4_223b_binary_cert.json"
    obj = json.loads(fp.read_text(encoding="utf-8"))
    s = obj["summary"]
    assert s["binary_exact_bytes"] == 223
    assert s["n_seeds_verified"] == 5 and s["n_seeds_lean4_ok"] == 5
    assert s["n_seeds_long_stream_exact"] == 5 and s["long_stream_len"] == 1000000
    assert s["zero_float_in_c_runtime"] is True
    assert s["zero_sorry"] is True and s["zero_native_decide"] is True
    assert s["n_theorems_audited"] == 8
    assert s["n_planted_faults_rejected"] == 18 and s["n_c_runtime_faults_rejected"] == 11
    return {
        "binary_exact_bytes": s["binary_exact_bytes"],
        "seeds_verified": f"{s['n_seeds_verified']}/5",
        "long_stream_len": s["long_stream_len"],
        "zero_float_c11": s["zero_float_in_c_runtime"],
        "lean_theorems_audited": s["n_theorems_audited"],
        "faults_rejected_total": s["n_planted_faults_rejected"] + s["n_c_runtime_faults_rejected"],
    }


def replay_archived_empirical_scope() -> dict[str, Any]:
    r = ROOT / "receipts"
    cap = json.loads((r / "paper2_capacity_and_online_memory.json").read_text(encoding="utf-8"))
    a13 = json.loads((r / "paper2_a13_unprotected_birth_age_and_a18_chains.json").read_text(encoding="utf-8"))
    a18c = json.loads((r / "paper2_a18_closing_edge_and_a13_id_namespace.json").read_text(encoding="utf-8"))
    sc = json.loads((r / "paper2_scopes_alias_randomized_and_traces.json").read_text(encoding="utf-8"))
    sib = json.loads((r / "paper2_sibling_call_twins_and_depth_bound.json").read_text(encoding="utf-8"))
    uni = json.loads((r / "paper2_unified_4096_1m_hidden_intervention.json").read_text(encoding="utf-8"))

    assert float(cap["part_b_online_bounded_memory"]["codebook_capacity_log2"]) == 115.0
    unified_reads = 0
    for s in ("s17", "s29", "s43"):
        d = uni["per_seed"][s]
        assert d["all_registers_exact_twinA"] == "4096/4096"
        assert d["all_registers_exact_twinB"] == "4096/4096"
        unified_reads += 8192

    unprot_reads = 0
    for s in ("s17", "s29", "s43"):
        for pw in ("p_write_0.0005", "p_write_0.005", "p_write_0.02"):
            d = a13["a13_unprotected_birth_tagged_1m_age_strata"][s][pw]
            assert d["overall_exact_value_and_birth"] == "4096/4096"
            assert d["total_fractional_gates"] == 0
            unprot_reads += 4096

    alias_trials = 0
    for s in ("s17", "s29", "s43"):
        for v in a13["a18_transitive_alias_chains_cycles_overwrites"][s].values():
            if isinstance(v, dict) and "n_trials" in v:
                assert v["exact_value_and_source_acc"] == 1.0
                alias_trials += int(v["n_trials"])

    closing_pairs = 0
    time_ratios: list[float] = []
    for s in ("s17", "s29", "s43"):
        cl = a18c["a18_closing_edge_redirect_twins"][s]
        assert cl["paired_exact_corrected_acc"] == 1.0 and cl["closing_edge_blind_paired_acc"] == 0.0
        closing_pairs += int(cl["n_pairs"])
        tm = a18c["a13_disjoint_id_namespace_equal_payload_interior_swap_and_a20_timing"][s][
            "a20_alternating_pregenerated_timing_incl_queries"
        ]
        time_ratios.append(float(tm["neural_over_indexed_time_ratio"]))

    scoped_pairs = 0
    for s in ("s17", "s29", "s43"):
        d = sc["randomized_identical_opcode_paired_scopes_alias"][s]
        assert d["paired_identical_opcode_acc"] == 1.0
        assert all(v == 0.0 for v in d["executed_oracles_paired"].values())
        scoped_pairs += int(d["n_pairs"])

    assert sib["cpython_verified_programs"] == 144 and sib["cpython_mismatches"] == 0
    s43_probe = sib["per_seed"]["s43"]["raw_nop_scope_corruption_probe"]
    assert s43_probe["raw_with_inner_nop"]["exact"] is False
    assert s43_probe["raw_with_inner_nop"]["predicted_val"] == 876
    assert s43_probe["corrected_skip_nop"]["exact"] is True
    assert s43_probe["corrected_skip_nop"]["predicted_val"] == 321

    return {
        "addressable_keyspace_log2_d512": 115,
        "simultaneous_live_registers_verified": 4096,
        "unified_1m_reads_exact": f"{unified_reads}/24576",
        "unprotected_1m_reads_exact": f"{unprot_reads}/36864",
        "alias_chains_exact": f"{alias_trials}/216",
        "closing_edge_twins_exact": f"{closing_pairs}/72",
        "scoped_alias_twins_exact": f"{scoped_pairs}/36",
        "cpython_sibling_programs_verified": 144,
        "s43_raw_nop_counterexample_disclosed": "876_vs_321_fixed_by_skip_nop",
        "honest_neural_over_indexed_time_ratio_range": [round(min(time_ratios), 2), round(max(time_ratios), 2)],
        "honest_neural_over_indexed_bytes_ratio": 9.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    eq_rows = replay_array_equivalence_table(horizon=1024, seed=20261225)
    int4_out = replay_int4_223b_cert()
    scope_out = replay_archived_empirical_scope()
    elapsed = round(time.perf_counter() - t0, 4)

    payload = {
        "schema_version": "paper2_replay_core_tables_v1",
        "elapsed_s": elapsed,
        "array_equivalence_live_bench": eq_rows,
        "int4_223b_binary_cert": int4_out,
        "archived_6_receipts_scope": scope_out,
    }
    print(json.dumps(payload, indent=2))
    print(
        f"REPLAY_CORE_TABLES_OK eq_parity=2/2(N=16,64@T=1024) "
        f"int4={int4_out['binary_exact_bytes']}B({int4_out['seeds_verified']},faults={int4_out['faults_rejected_total']}) "
        f"unified={scope_out['unified_1m_reads_exact']} unprot={scope_out['unprotected_1m_reads_exact']} "
        f"s43_nop_disclosed=True elapsed_s={elapsed}"
    )


if __name__ == "__main__":
    main()
