import time

import numpy as np

SILENT_INIT_DECISION = 0xAA55

def build_workload(seed=88130):
    rng = np.random.default_rng(seed)
    num_places = 48
    num_topics = 32
    num_unknowns = num_places + num_topics
    num_requests = num_places * num_topics

    evidence_mats = rng.normal(0.0, 1.0, size=(num_unknowns, 16, 4))
    evidence_vecs = rng.normal(0.0, 1.0, size=(num_unknowns, 16))

    place_procs = []
    for i in range(24):
        place_procs.append({
            "a": int(rng.integers(1, 7)),
            "b": int(rng.integers(0, 16)),
            "mask": int(rng.integers(1, 256)),
            "rot": int(rng.integers(0, 8)),
        })

    topic_procs = []
    for i in range(16):
        topic_procs.append({
            "a": int(rng.integers(1, 7)),
            "b": int(rng.integers(0, 16)),
            "mask": int(rng.integers(1, 256)),
            "rot": int(rng.integers(0, 8)),
        })

    cross_procs = []
    for i in range(32):
        cross_procs.append({
            "mix": int(rng.integers(1, 15)),
            "xor_const": int(rng.integers(0, 65536)),
            "bias": int(rng.integers(0, 64)),
        })

    silent_procs = []
    for k in range(32):
        silent_procs.append({
            "active_mask": 0,
            "partner_mask": 0,
            "salt": int((k * 17 + 5) & 0xFFFF),
        })

    silent_route_map = {}
    silent_pairs = []
    for k in range(32):
        pa = k
        ta = k
        pb = 32 + (k % 16)
        tb = (k + 16) % num_topics
        ra = pa * num_topics + ta
        rb = pb * num_topics + tb
        assert ra not in silent_route_map and rb not in silent_route_map and ra != rb
        silent_route_map[ra] = (k, 0)
        silent_route_map[rb] = (k, 1)
        silent_pairs.append({
            "pair_id": k,
            "label": "seed_88130_canonical" if k == 0 else f"silent_pair_{k}",
            "route_a": ra,
            "route_b": rb,
        })

    routes = []
    for p in range(num_places):
        for t in range(num_topics):
            rid = p * num_topics + t
            silent_info = silent_route_map.get(rid)
            routes.append({
                "rid": rid,
                "p": p,
                "t": t,
                "place_u": p,
                "topic_u": num_places + t,
                "proc_p": p // 2,
                "proc_t": t // 2,
                "proc_c": (p // 6) * 4 + (t // 8),
                "silent_id": silent_info[0] if silent_info is not None else -1,
                "silent_role": silent_info[1] if silent_info is not None else -1,
            })

    return {
        "seed": seed,
        "num_places": num_places,
        "num_topics": num_topics,
        "num_unknowns": num_unknowns,
        "num_requests": num_requests,
        "evidence_mats": evidence_mats,
        "evidence_vecs": evidence_vecs,
        "place_procs": place_procs,
        "topic_procs": topic_procs,
        "cross_procs": cross_procs,
        "silent_procs": silent_procs,
        "silent_pairs": silent_pairs,
        "routes": routes,
    }

def resolve_unknown_solver(mat, vec):
    state = vec
    acc = np.zeros(4, dtype=np.float64)
    for step in range(4):
        proj = state @ mat
        acc = acc + np.maximum(0.0, proj + 0.15 * float(step))
        state = np.tanh(state * 0.85 + 0.1 * float(step + 1))
    val = int(np.argmax(acc))
    ops = 4 * (16 * 4 * 2 + 16 * 3 + 4 * 3)
    return val, ops

def eval_route_uncompiled(route, p_val, t_val, state):
    ops = 0
    sid = route["silent_id"]
    if sid >= 0:
        sp = state["silent_procs"][sid]
        role = route["silent_role"]
        decision = 0
        for bit in range(16):
            base_bit = (SILENT_INIT_DECISION >> bit) & 1
            m_word = sp["active_mask"] if role == 0 else sp["partner_mask"]
            m_bit = (m_word >> bit) & 1
            feat_bit = ((p_val + 2 * t_val + bit + role + sp["salt"]) & 1)
            out_bit = base_bit ^ (m_bit & (1 if role == 0 else feat_bit))
            decision |= (out_bit << bit)
            ops += 8
        return decision, ops

    pp = state["place_procs"][route["proc_p"]]
    tp = state["topic_procs"][route["proc_t"]]
    cp = state["cross_procs"][route["proc_c"]]

    s1 = 0
    for bit in range(8):
        v = ((p_val * pp["a"] + pp["b"] + bit * 3) ^ pp["mask"]) >> ((bit + pp["rot"]) & 3)
        s1 |= ((v & 1) << bit)
        ops += 6

    s2 = 0
    for bit in range(8):
        v = ((t_val * tp["a"] + tp["b"] + bit * 5) ^ tp["mask"]) >> ((bit + tp["rot"]) & 3)
        s2 |= ((v & 1) << bit)
        ops += 6

    combined = (s1 << 8) | s2
    decision = 0
    for bit in range(16):
        cbit = (combined >> bit) & 1
        xbit = (cp["xor_const"] >> bit) & 1
        mbit = ((p_val * cp["mix"] + t_val * 3 + cp["bias"] + bit) >> 1) & 1
        decision |= ((cbit ^ xbit ^ mbit) << bit)
        ops += 7

    return decision, ops

def compile_route_table(route, state):
    table = [0] * 16
    compile_ops = 0
    sid = route["silent_id"]
    if sid >= 0:
        sp = state["silent_procs"][sid]
        role = route["silent_role"]
        m_word = sp["active_mask"] if role == 0 else sp["partner_mask"]
        if m_word == 0:
            for idx in range(16):
                table[idx] = SILENT_INIT_DECISION
            return table, 16
        for pv in range(4):
            for tv in range(4):
                d, o = eval_route_uncompiled(route, pv, tv, state)
                table[(pv << 2) | tv] = d
                compile_ops += o
        return table, compile_ops

    pp = state["place_procs"][route["proc_p"]]
    tp = state["topic_procs"][route["proc_t"]]
    cp = state["cross_procs"][route["proc_c"]]

    s1_by_p = [0] * 4
    for pv in range(4):
        s1 = 0
        for bit in range(8):
            v = ((pv * pp["a"] + pp["b"] + bit * 3) ^ pp["mask"]) >> ((bit + pp["rot"]) & 3)
            s1 |= ((v & 1) << bit)
        s1_by_p[pv] = s1
        compile_ops += 24

    s2_by_t = [0] * 4
    for tv in range(4):
        s2 = 0
        for bit in range(8):
            v = ((tv * tp["a"] + tp["b"] + bit * 5) ^ tp["mask"]) >> ((bit + tp["rot"]) & 3)
            s2 |= ((v & 1) << bit)
        s2_by_t[tv] = s2
        compile_ops += 24

    for pv in range(4):
        for tv in range(4):
            comb = (s1_by_p[pv] << 8) | s2_by_t[tv]
            mix_word = 0
            for bit in range(16):
                mbit = ((pv * cp["mix"] + tv * 3 + cp["bias"] + bit) >> 1) & 1
                mix_word |= (mbit << bit)
            table[(pv << 2) | tv] = comb ^ cp["xor_const"] ^ mix_word
            compile_ops += 18
    return table, compile_ops

def build_event_stream(base_workload, seed=88130):
    rng = np.random.default_rng(seed + 1)
    events = []
    num_u = base_workload["num_unknowns"]

    events.append({
        "trial": 1,
        "kind": "silent_proc_replace",
        "silent_id": 0,
        "new_active_mask": 0x0F0F,
        "new_partner_mask": 0x0000,
        "is_silent_lesson_edit": True,
    })

    for t_idx in range(2, 51):
        rem = (t_idx - 2) % 49
        if rem < 9:
            sid = rem + 1
            events.append({
                "trial": t_idx,
                "kind": "silent_proc_replace",
                "silent_id": sid,
                "new_active_mask": int(rng.integers(1, 65535)),
                "new_partner_mask": 0 if (sid % 2 == 1) else int(rng.integers(1, 65535)),
                "is_silent_lesson_edit": True,
            })
        elif rem < 29:
            uid = int(rng.integers(0, num_u))
            new_vec = rng.normal(0.0, 1.8, size=(16,))
            events.append({
                "trial": t_idx,
                "kind": "unknown_edit",
                "unknown_id": uid,
                "new_vec": new_vec,
                "is_silent_lesson_edit": False,
            })
        elif rem < 44:
            sub = rem % 3
            if sub == 0:
                pid = int(rng.integers(0, 24))
                events.append({
                    "trial": t_idx,
                    "kind": "place_proc_replace",
                    "proc_id": pid,
                    "new_proc": {
                        "a": int(rng.integers(1, 7)),
                        "b": int(rng.integers(0, 16)),
                        "mask": int(rng.integers(1, 256)),
                        "rot": int(rng.integers(0, 8)),
                    },
                    "is_silent_lesson_edit": False,
                })
            elif sub == 1:
                tid = int(rng.integers(0, 16))
                events.append({
                    "trial": t_idx,
                    "kind": "topic_proc_replace",
                    "proc_id": tid,
                    "new_proc": {
                        "a": int(rng.integers(1, 7)),
                        "b": int(rng.integers(0, 16)),
                        "mask": int(rng.integers(1, 256)),
                        "rot": int(rng.integers(0, 8)),
                    },
                    "is_silent_lesson_edit": False,
                })
            else:
                cid = int(rng.integers(0, 32))
                events.append({
                    "trial": t_idx,
                    "kind": "cross_proc_replace",
                    "proc_id": cid,
                    "new_proc": {
                        "mix": int(rng.integers(1, 15)),
                        "xor_const": int(rng.integers(0, 65536)),
                        "bias": int(rng.integers(0, 64)),
                    },
                    "is_silent_lesson_edit": False,
                })
        else:
            uid = int(rng.integers(0, num_u))
            events.append({
                "trial": t_idx,
                "kind": "noop_unknown_nudge",
                "unknown_id": uid,
                "nudge_scale": 1e-6,
                "is_silent_lesson_edit": False,
            })

    assert len(events) == 50, len(events)
    return events

def clone_state(wl):
    return {
        "evidence_mats": wl["evidence_mats"].copy(),
        "evidence_vecs": wl["evidence_vecs"].copy(),
        "place_procs": [dict(x) for x in wl["place_procs"]],
        "topic_procs": [dict(x) for x in wl["topic_procs"]],
        "cross_procs": [dict(x) for x in wl["cross_procs"]],
        "silent_procs": [dict(x) for x in wl["silent_procs"]],
    }

def apply_event(state, event):
    kind = event["kind"]
    if kind == "unknown_edit":
        state["evidence_vecs"][event["unknown_id"]] = event["new_vec"].copy()
    elif kind == "noop_unknown_nudge":
        state["evidence_vecs"][event["unknown_id"]] = state["evidence_vecs"][event["unknown_id"]] + event["nudge_scale"]
    elif kind == "place_proc_replace":
        state["place_procs"][event["proc_id"]] = dict(event["new_proc"])
    elif kind == "topic_proc_replace":
        state["topic_procs"][event["proc_id"]] = dict(event["new_proc"])
    elif kind == "cross_proc_replace":
        state["cross_procs"][event["proc_id"]] = dict(event["new_proc"])
    elif kind == "silent_proc_replace":
        sp = state["silent_procs"][event["silent_id"]]
        sp["active_mask"] = event["new_active_mask"]
        sp["partner_mask"] = event["new_partner_mask"]
    else:
        raise ValueError(kind)

def build_dependency_index(wl):
    by_unknown = {u: [] for u in range(wl["num_unknowns"])}
    by_place_proc = {i: [] for i in range(24)}
    by_topic_proc = {i: [] for i in range(16)}
    by_cross_proc = {i: [] for i in range(32)}
    by_silent_proc = {i: [] for i in range(32)}
    for r in wl["routes"]:
        rid = r["rid"]
        by_unknown[r["place_u"]].append(rid)
        by_unknown[r["topic_u"]].append(rid)
        if r["silent_id"] >= 0:
            by_silent_proc[r["silent_id"]].append(rid)
        else:
            by_place_proc[r["proc_p"]].append(rid)
            by_topic_proc[r["proc_t"]].append(rid)
            by_cross_proc[r["proc_c"]].append(rid)
    return {
        "unknown": by_unknown,
        "place_proc": by_place_proc,
        "topic_proc": by_topic_proc,
        "cross_proc": by_cross_proc,
        "silent_proc": by_silent_proc,
    }

def route_key_for_table(route):
    if route["silent_id"] >= 0:
        return ("silent", route["silent_id"], route["silent_role"])
    return ("reg", route["proc_p"], route["proc_t"], route["proc_c"])

def affected_routes_for_event(event, dep_index):
    kind = event["kind"]
    if kind in ("unknown_edit", "noop_unknown_nudge"):
        return dep_index["unknown"][event["unknown_id"]]
    if kind == "place_proc_replace":
        return dep_index["place_proc"][event["proc_id"]]
    if kind == "topic_proc_replace":
        return dep_index["topic_proc"][event["proc_id"]]
    if kind == "cross_proc_replace":
        return dep_index["cross_proc"][event["proc_id"]]
    if kind == "silent_proc_replace":
        return dep_index["silent_proc"][event["silent_id"]]
    raise ValueError(kind)

def run_arm0_naive(wl, events):
    state = clone_state(wl)
    routes = wl["routes"]
    mats = state["evidence_mats"]
    vecs = state["evidence_vecs"]

    history = []
    total_queries = 0
    total_ops = 0
    total_woken = 0

    t0 = time.perf_counter()
    init_out = [0] * len(routes)
    for r in routes:
        pv, o1 = resolve_unknown_solver(mats[r["place_u"]], vecs[r["place_u"]])
        tv, o2 = resolve_unknown_solver(mats[r["topic_u"]], vecs[r["topic_u"]])
        d, o3 = eval_route_uncompiled(r, pv, tv, state)
        init_out[r["rid"]] = d
        total_queries += 2
        total_ops += o1 + o2 + o3
    init_ms = (time.perf_counter() - t0) * 1000.0

    t_stream0 = time.perf_counter()
    stream_queries = 0
    stream_ops = 0
    for ev in events:
        apply_event(state, ev)
        vecs = state["evidence_vecs"]
        out = [0] * len(routes)
        for r in routes:
            pv, o1 = resolve_unknown_solver(mats[r["place_u"]], vecs[r["place_u"]])
            tv, o2 = resolve_unknown_solver(mats[r["topic_u"]], vecs[r["topic_u"]])
            d, o3 = eval_route_uncompiled(r, pv, tv, state)
            out[r["rid"]] = d
            stream_queries += 2
            stream_ops += o1 + o2 + o3
            total_woken += 1
        history.append(out)
    stream_ms = (time.perf_counter() - t_stream0) * 1000.0

    return {
        "arm": "Arm 0 (Naive Recompute)",
        "init_out": init_out,
        "history": history,
        "init_ms": init_ms,
        "stream_ms": stream_ms,
        "stream_queries": stream_queries,
        "total_queries_incl_init": total_queries + stream_queries,
        "stream_ops": stream_ops,
        "total_ops_incl_init": total_ops + stream_ops,
        "stream_operators_woken": total_woken,
        "mean_activation_sparsity_pct": 100.0,
    }

def run_arm2_present_output_merge(wl, events, dep_index):
    state = clone_state(wl)
    routes = wl["routes"]
    mats = state["evidence_mats"]
    vecs = state["evidence_vecs"]

    tables = {}
    t0 = time.perf_counter()
    init_ops = 0
    init_queries = 0
    for r in routes:
        k = route_key_for_table(r)
        if k not in tables:
            tbl, cops = compile_route_table(r, state)
            tables[k] = tbl
            init_ops += cops

    u_cache = [0] * wl["num_unknowns"]
    for u in range(wl["num_unknowns"]):
        val, o = resolve_unknown_solver(mats[u], vecs[u])
        u_cache[u] = val
        init_queries += 1
        init_ops += o

    cur_out = [0] * len(routes)
    buckets = {}
    route_to_bucket = [0] * len(routes)
    for r in routes:
        d = tables[route_key_for_table(r)][(u_cache[r["place_u"]] << 2) | u_cache[r["topic_u"]]]
        cur_out[r["rid"]] = d
        route_to_bucket[r["rid"]] = d
        if d not in buckets:
            buckets[d] = [r["rid"]]
        else:
            buckets[d].append(r["rid"])
        init_ops += 2
    bucket_reps = {d: members[0] for d, members in buckets.items()}
    init_ms = (time.perf_counter() - t0) * 1000.0

    history = []
    stream_queries = 0
    stream_ops = 0
    total_woken = 0

    t_stream0 = time.perf_counter()
    for ev in events:
        apply_event(state, ev)
        vecs = state["evidence_vecs"]
        if ev["kind"] in ("unknown_edit", "noop_unknown_nudge"):
            uid = ev["unknown_id"]
            val, o = resolve_unknown_solver(mats[uid], vecs[uid])
            u_cache[uid] = val
            stream_queries += 1
            stream_ops += o
        elif ev["kind"] in ("place_proc_replace", "topic_proc_replace", "cross_proc_replace", "silent_proc_replace"):
            rebuilt = set()
            for rid in affected_routes_for_event(ev, dep_index):
                r = routes[rid]
                k = route_key_for_table(r)
                if k not in rebuilt:
                    tbl, cops = compile_route_table(r, state)
                    tables[k] = tbl
                    stream_ops += cops
                    rebuilt.add(k)

        touched_buckets = set()
        for rid in affected_routes_for_event(ev, dep_index):
            touched_buckets.add(route_to_bucket[rid])

        for bkey in touched_buckets:
            rep_rid = bucket_reps[bkey]
            rep_r = routes[rep_rid]
            new_d = tables[route_key_for_table(rep_r)][(u_cache[rep_r["place_u"]] << 2) | u_cache[rep_r["topic_u"]]]
            stream_ops += 2
            total_woken += 1
            for member_rid in buckets[bkey]:
                cur_out[member_rid] = new_d

        history.append(list(cur_out))
    stream_ms = (time.perf_counter() - t_stream0) * 1000.0

    return {
        "arm": "Arm 2 (Present-Output Merge — Naive Memoization)",
        "history": history,
        "merged_bucket_count": len(buckets),
        "silent_bucket_size": len(buckets.get(SILENT_INIT_DECISION, [])),
        "init_ms": init_ms,
        "stream_ms": stream_ms,
        "stream_queries": stream_queries,
        "total_queries_incl_init": init_queries + stream_queries,
        "stream_ops": stream_ops,
        "total_ops_incl_init": init_ops + stream_ops,
        "stream_operators_woken": total_woken,
        "mean_activation_sparsity_pct": round(100.0 * total_woken / (len(events) * len(routes)), 4),
    }

def run_arm4_triple_compound(wl, events, dep_index):
    state = clone_state(wl)
    routes = wl["routes"]
    mats = state["evidence_mats"]
    vecs = state["evidence_vecs"]

    tables = {}
    t0 = time.perf_counter()
    init_ops = 0
    init_queries = 0
    for r in routes:
        k = route_key_for_table(r)
        if k not in tables:
            tbl, cops = compile_route_table(r, state)
            tables[k] = tbl
            init_ops += cops

    u_cache = [0] * wl["num_unknowns"]
    for u in range(wl["num_unknowns"]):
        val, o = resolve_unknown_solver(mats[u], vecs[u])
        u_cache[u] = val
        init_queries += 1
        init_ops += o

    cur_out = [0] * len(routes)
    for r in routes:
        cur_out[r["rid"]] = tables[route_key_for_table(r)][(u_cache[r["place_u"]] << 2) | u_cache[r["topic_u"]]]
        init_ops += 2
    init_ms = (time.perf_counter() - t0) * 1000.0

    history = []
    stream_queries = 0
    stream_ops = 0
    total_woken = 0
    suppressed_noop_nudge = 0
    suppressed_same_class = 0

    t_stream0 = time.perf_counter()
    for ev in events:
        apply_event(state, ev)
        vecs = state["evidence_vecs"]
        kind = ev["kind"]
        if kind in ("unknown_edit", "noop_unknown_nudge"):
            uid = ev["unknown_id"]
            old_val = u_cache[uid]
            new_val, o = resolve_unknown_solver(mats[uid], vecs[uid])
            stream_queries += 1
            stream_ops += o
            if new_val == old_val:
                if kind == "noop_unknown_nudge":
                    suppressed_noop_nudge += 1
                else:
                    suppressed_same_class += 1
                history.append(list(cur_out))
                continue
            u_cache[uid] = new_val
            for rid in dep_index["unknown"][uid]:
                r = routes[rid]
                cur_out[rid] = tables[route_key_for_table(r)][(u_cache[r["place_u"]] << 2) | u_cache[r["topic_u"]]]
                stream_ops += 2
                total_woken += 1
        else:
            affected = affected_routes_for_event(ev, dep_index)
            rebuilt = set()
            changed_keys = set()
            for rid in affected:
                r = routes[rid]
                k = route_key_for_table(r)
                if k not in rebuilt:
                    old_tbl = tables[k]
                    new_tbl, cops = compile_route_table(r, state)
                    tables[k] = new_tbl
                    stream_ops += cops
                    rebuilt.add(k)
                    if new_tbl != old_tbl:
                        changed_keys.add(k)
            for rid in affected:
                r = routes[rid]
                k = route_key_for_table(r)
                if k in changed_keys:
                    cur_out[rid] = tables[k][(u_cache[r["place_u"]] << 2) | u_cache[r["topic_u"]]]
                    stream_ops += 2
                    total_woken += 1
        history.append(list(cur_out))
    stream_ms = (time.perf_counter() - t_stream0) * 1000.0

    return {
        "arm": "Arm 4 (Triple Compound — Lever 1 x Lever 2 x Lever 3)",
        "history": history,
        "init_ms": init_ms,
        "stream_ms": stream_ms,
        "stream_queries": stream_queries,
        "total_queries_incl_init": init_queries + stream_queries,
        "stream_ops": stream_ops,
        "total_ops_incl_init": init_ops + stream_ops,
        "stream_operators_woken": total_woken,
        "suppressed_zero_spike_trials": suppressed_noop_nudge + suppressed_same_class,
        "suppressed_noop_nudge_trials": suppressed_noop_nudge,
        "suppressed_same_class_trials": suppressed_same_class,
        "mean_activation_sparsity_pct": round(100.0 * total_woken / (len(events) * len(routes)), 4),
    }

def evaluate_against_truth(arm_res, truth_history, events, silent_pairs):
    total_evals = 0
    total_mismatches = 0
    silent_edit_trials = 0
    silent_corrupted_trials = 0
    silent_corrupted_route_evals = 0
    seed_88130_corrupted = False

    for t_idx, ev in enumerate(events):
        pred = arm_res["history"][t_idx]
        ref = truth_history[t_idx]
        trial_mismatch = 0
        for rid in range(len(ref)):
            total_evals += 1
            if pred[rid] != ref[rid]:
                total_mismatches += 1
                trial_mismatch += 1
        if ev["is_silent_lesson_edit"]:
            silent_edit_trials += 1
            sid = ev["silent_id"]
            pair = silent_pairs[sid]
            ra = pair["route_a"]
            rb = pair["route_b"]
            pair_bad = int(pred[ra] != ref[ra]) + int(pred[rb] != ref[rb])
            if trial_mismatch > 0:
                silent_corrupted_trials += 1
                silent_corrupted_route_evals += trial_mismatch
            if sid == 0 and pair_bad > 0:
                seed_88130_corrupted = True

    return {
        "total_route_evals": total_evals,
        "total_mismatches": total_mismatches,
        "exact_match_pct": round(100.0 * (total_evals - total_mismatches) / total_evals, 4),
        "silent_edit_trials": silent_edit_trials,
        "silent_corrupted_trials": silent_corrupted_trials,
        "silent_corrupted_route_evals": silent_corrupted_route_evals,
        "seed_88130_corrupted": seed_88130_corrupted,
    }
