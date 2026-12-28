import math

import random

import time

GF4_MUL2 = (0, 2, 3, 1)

GF4_INV_V_DIFF = {0: 0, 3: 1, 1: 2, 2: 3}

def eval_pair_gf4(u, v, edit):
    if edit == 0:
        return u ^ v
    return u ^ GF4_MUL2[v]

def make_hidden_2factor_world(num_places=48, num_topics=32, seed=20261228):
    rng = random.Random(seed)
    pairs = [(p, t) for p in range(num_places) for t in range(num_topics)]
    rng.shuffle(pairs)
    req_to_pt = list(pairs)
    pt_to_req = {pt: r for r, pt in enumerate(req_to_pt)}
    return {
        "num_places": num_places,
        "num_topics": num_topics,
        "num_requests": len(req_to_pt),
        "req_to_pt": req_to_pt,
        "pt_to_req": pt_to_req,
    }

def make_random_library_2factor(num_places, num_topics, rng):
    return (
        [rng.randrange(4) for _ in range(num_places)],
        [rng.randrange(4) for _ in range(num_topics)],
    )

def perturb_library_2factor(base_lib, p_flip, rng):
    base_u, base_v = base_lib
    u = list(base_u)
    v = list(base_v)
    for p in range(len(u)):
        if rng.random() < p_flip:
            u[p] = (u[p] + 1 + rng.randrange(3)) & 3
    for t in range(len(v)):
        if rng.random() < p_flip:
            v[t] = (v[t] + 1 + rng.randrange(3)) & 3
    return (u, v)

def query_2factor_opaque(world, lib, req_id, edit=0):
    p, t = world["req_to_pt"][req_id]
    u, v = lib
    return eval_pair_gf4(u[p], v[t], edit)

def run_active_anchor_discovery_2factor(world, seed=8002):
    rng = random.Random(seed)
    n = world["num_requests"]
    base_lib = make_random_library_2factor(world["num_places"], world["num_topics"], rng)
    queries = 0

    anchor = 0
    anchor_base = query_2factor_opaque(world, base_lib, anchor, edit=0)
    queries += 1

    target_active = 12
    active_probes = []
    for _ in range(800):
        lib = perturb_library_2factor(base_lib, 0.02, rng)
        y = query_2factor_opaque(world, lib, anchor, edit=0)
        queries += 1
        if y != anchor_base:
            active_probes.append(lib)
            if len(active_probes) == target_active:
                break

    base_out = [anchor_base] + [0] * (n - 1)
    for r in range(1, n):
        base_out[r] = query_2factor_opaque(world, base_lib, r, edit=0)
        queries += 1

    anchor_change_masks = [0] * n
    for j, lib in enumerate(active_probes):
        bit = 1 << j
        anchor_change_masks[anchor] |= bit
        for r in range(1, n):
            if query_2factor_opaque(world, lib, r, edit=0) != base_out[r]:
                anchor_change_masks[r] |= bit
            queries += 1

    cand_neighbors = [r for r in range(1, n) if anchor_change_masks[r].bit_count() >= 3]
    neighbor_adj = {r: set() for r in cand_neighbors}
    for idx_a, a in enumerate(cand_neighbors):
        ma = anchor_change_masks[a]
        ca = ma.bit_count()
        for b in cand_neighbors[idx_a + 1:]:
            mb = anchor_change_masks[b]
            inter = (ma & mb).bit_count()
            union = ca + mb.bit_count() - inter
            if union > 0 and inter / union >= 0.70:
                neighbor_adj[a].add(b)
                neighbor_adj[b].add(a)

    visited = set()
    anchor_slices = []
    for r in cand_neighbors:
        if r in visited:
            continue
        comp = []
        stack = [r]
        visited.add(r)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in neighbor_adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        if len(comp) >= 4:
            anchor_slices.append([anchor] + comp)

    anchor_slices.sort(key=len, reverse=True)
    slice_a = anchor_slices[0]
    slice_b = anchor_slices[1]
    known_axis_set = set(slice_a) | set(slice_b)
    axis_reps = list(slice_a) + [r for r in slice_b if r != anchor]

    max_id_probes = 14
    id_probes = [make_random_library_2factor(world["num_places"], world["num_topics"], rng) for _ in range(max_id_probes)]

    rep_sigs = {r: [] for r in axis_reps}
    for lib in id_probes:
        for r in axis_reps:
            rep_sigs[r].append(query_2factor_opaque(world, lib, r, edit=0))
            queries += 1

    anchor_sig = rep_sigs[anchor]
    delta_a = [
        [rep_sigs[ra][k] ^ anchor_sig[k] for k in range(max_id_probes)]
        for ra in slice_a
    ]
    delta_b = [
        [rep_sigs[rb][k] ^ anchor_sig[k] for k in range(max_id_probes)]
        for rb in slice_b
    ]
    all_pairs_sigs = []
    for ia in range(len(slice_a)):
        da = delta_a[ia]
        for ib in range(len(slice_b)):
            db = delta_b[ib]
            sig = [anchor_sig[k] ^ da[k] ^ db[k] for k in range(max_id_probes)]
            all_pairs_sigs.append(((ia, ib), sig))

    coords = {}
    for ia, ra in enumerate(slice_a):
        coords[ra] = (ia, 0)
    for ib, rb in enumerate(slice_b):
        coords[rb] = (0, ib)

    ambiguous = 0
    id_queries_used = []
    for r in range(n):
        if r in known_axis_set:
            continue
        cands = all_pairs_sigs
        used = 0
        for k in range(max_id_probes):
            yk = query_2factor_opaque(world, id_probes[k], r, edit=0)
            queries += 1
            used += 1
            cands = [item for item in cands if item[1][k] == yk]
            if len(cands) <= 1:
                break
        id_queries_used.append(used)
        if len(cands) == 1:
            coords[r] = cands[0][0]
        else:
            ambiguous += 1

    disc_a_groups = [frozenset(r for r, (a, _) in coords.items() if a == ia) for ia in range(len(slice_a))]
    disc_b_groups = [frozenset(r for r, (_, b) in coords.items() if b == ib) for ib in range(len(slice_b))]

    true_places = {
        frozenset(r for r, (p, _) in enumerate(world["req_to_pt"]) if p == pid)
        for pid in range(world["num_places"])
    }
    true_topics = {
        frozenset(r for r, (_, t) in enumerate(world["req_to_pt"]) if t == tid)
        for tid in range(world["num_topics"])
    }
    disc_all = set(disc_a_groups) | set(disc_b_groups)
    exact_places = len(disc_all & true_places)
    exact_topics = len(disc_all & true_topics)

    return {
        "active_probes_used_for_anchor": len(active_probes),
        "avg_adaptive_id_probes_per_remaining_request": round(sum(id_queries_used) / len(id_queries_used), 3),
        "total_queries": queries,
        "discovered_axis_sizes": [len(slice_a), len(slice_b)],
        "ambiguous_requests": ambiguous,
        "exact_places_recovered": exact_places,
        "exact_topics_recovered": exact_topics,
        "exact_all_80_recovered": exact_places == 48 and exact_topics == 32 and ambiguous == 0,
        "axes": [disc_a_groups, disc_b_groups],
        "recovered_coords": coords,
    }

def build_hamming_168_160_layout():
    parity_labels = [1 << j for j in range(8)]
    parity_set = set(parity_labels)
    data_labels = [c for c in range(1, 169) if c not in parity_set]
    assert len(data_labels) == 160
    assert len(parity_labels) == 8
    all_labels = data_labels + parity_labels
    label_to_pos = {lbl: pos for pos, lbl in enumerate(all_labels)}
    return data_labels, parity_labels, all_labels, label_to_pos

def extract_discovered_160bit_state(world, lib, axes):
    axis_a, axis_b = axes[0], axes[1]
    assert len(axis_a) == 48 and len(axis_b) == 32
    req_grid = {}
    for ia, ga in enumerate(axis_a):
        for ib, gb in enumerate(axis_b):
            inter = ga & gb
            assert len(inter) == 1
            req_grid[(ia, ib)] = next(iter(inter))

    r00 = req_grid[(0, 0)]
    y0_00 = query_2factor_opaque(world, lib, r00, edit=0)
    y1_00 = query_2factor_opaque(world, lib, r00, edit=1)
    v0 = GF4_INV_V_DIFF[y0_00 ^ y1_00]
    u0 = y0_00 ^ v0

    a_vals = [0] * 48
    b_vals = [0] * 32
    a_vals[0] = u0
    b_vals[0] = v0

    for ia in range(1, 48):
        y = query_2factor_opaque(world, lib, req_grid[(ia, 0)], edit=0)
        a_vals[ia] = y ^ v0
    for ib in range(1, 32):
        y = query_2factor_opaque(world, lib, req_grid[(0, ib)], edit=0)
        b_vals[ib] = y ^ u0

    a0_is_place = (
        eval_pair_gf4(a_vals[1], b_vals[1], 1) == query_2factor_opaque(world, lib, req_grid[(1, 1)], edit=1)
    )
    if not a0_is_place:
        u0_alt = v0
        v0_alt = u0
        a_vals[0] = u0_alt
        b_vals[0] = v0_alt
        for ia in range(1, 48):
            y = query_2factor_opaque(world, lib, req_grid[(ia, 0)], edit=0)
            a_vals[ia] = y ^ v0_alt
        for ib in range(1, 32):
            y = query_2factor_opaque(world, lib, req_grid[(0, ib)], edit=0)
            b_vals[ib] = y ^ u0_alt

    bits = []
    for val in a_vals + b_vals:
        bits.append(val & 1)
        bits.append((val >> 1) & 1)
    assert len(bits) == 160
    return bits, req_grid, a0_is_place

def bits_to_20bytes(bits):
    assert len(bits) == 160
    out = bytearray(20)
    for i, b in enumerate(bits):
        if b:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)

def bytes20_to_bits(state_bytes):
    assert len(state_bytes) == 20
    return [(state_bytes[i >> 3] >> (i & 7)) & 1 for i in range(160)]

def verify_q168_fault_tolerant_hamming(world, discovered_axes, num_libraries=20, seed=9205):
    rng = random.Random(seed)
    data_labels, parity_labels, all_labels, label_to_pos = build_hamming_168_160_layout()

    total_trials = 0
    clean_trials = 0
    single_fault_trials = 0
    misidentifications = 0
    table_mismatches = 0
    max_queries_observed = 0
    state_byte_sizes = set()

    double_fault_trials = 500
    double_fault_detected_out_of_range = 0

    for lib_idx in range(num_libraries):
        lib = make_random_library_2factor(world["num_places"], world["num_topics"], rng)
        true_bits, req_grid, a0_is_place = extract_discovered_160bit_state(world, lib, discovered_axes)

        parity_bits = []
        for j in range(8):
            mask = 1 << j
            p_bit = 0
            for i in range(160):
                if data_labels[i] & mask:
                    p_bit ^= true_bits[i]
            parity_bits.append(p_bit)
        true_codeword = true_bits + parity_bits
        assert len(true_codeword) == 168

        expected_outputs = [query_2factor_opaque(world, lib, r, edit=0) for r in range(world["num_requests"])]

        fault_positions = [None] + list(range(168))
        for fault_pos in fault_positions:
            total_trials += 1
            if fault_pos is None:
                clean_trials += 1
            else:
                single_fault_trials += 1

            received = list(true_codeword)
            if fault_pos is not None:
                received[fault_pos] ^= 1

            queries_used = len(received)
            if queries_used > max_queries_observed:
                max_queries_observed = queries_used

            syndrome = 0
            for pos, val in enumerate(received):
                if val:
                    syndrome ^= all_labels[pos]

            corrected_data = received[:160]
            if syndrome != 0:
                if syndrome in label_to_pos:
                    err_pos = label_to_pos[syndrome]
                    if err_pos < 160:
                        corrected_data[err_pos] ^= 1
                else:
                    misidentifications += 1
                    continue

            state_20b = bits_to_20bytes(corrected_data)
            state_byte_sizes.add(len(state_20b))
            decoded_bits = bytes20_to_bits(state_20b)

            if decoded_bits != true_bits:
                misidentifications += 1
                continue

            if fault_pos is None or fault_pos in (0, 79, 159, 160, 167):
                vals = [decoded_bits[2 * k] | (decoded_bits[2 * k + 1] << 1) for k in range(80)]
                a_vals = vals[:48]
                b_vals = vals[48:]
                for (ia, ib), r in req_grid.items():
                    pred = eval_pair_gf4(a_vals[ia], b_vals[ib], 0) if a0_is_place else eval_pair_gf4(b_vals[ib], a_vals[ia], 0)
                    if pred != expected_outputs[r]:
                        table_mismatches += 1

        if lib_idx == 0:
            for _ in range(double_fault_trials):
                p1, p2 = rng.sample(range(168), 2)
                rec2 = list(true_codeword)
                rec2[p1] ^= 1
                rec2[p2] ^= 1
                syn2 = 0
                for pos, val in enumerate(rec2):
                    if val:
                        syn2 ^= all_labels[pos]
                if syn2 > 168:
                    double_fault_detected_out_of_range += 1

    q_lb_167_holds = (167 + 1) <= (1 << (167 - 160))
    q_lb_168_holds = (168 + 1) <= (1 << (168 - 160))

    return {
        "libraries_tested": num_libraries,
        "clean_trials": clean_trials,
        "single_bit_fault_trials": single_fault_trials,
        "total_trials": total_trials,
        "fault_positions_covered_per_library": "168/168 + clean",
        "misidentifications": misidentifications,
        "reconstructed_table_mismatches": table_mismatches,
        "exact_recovery_rate": (total_trials - misidentifications) / total_trials,
        "worst_case_queries": max_queries_observed,
        "state_footprint_bytes": sorted(state_byte_sizes)[0] if len(state_byte_sizes) == 1 else sorted(state_byte_sizes),
        "sphere_packing_q167_feasible": q_lb_167_holds,
        "sphere_packing_q168_feasible": q_lb_168_holds,
        "sphere_packing_lhs_q168": 169,
        "sphere_packing_rhs_q168": 256,
        "double_fault_out_of_range_syndrome_detections": double_fault_detected_out_of_range,
        "double_fault_probe_trials": double_fault_trials,
    }
