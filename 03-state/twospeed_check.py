from fractions import Fraction
from functools import lru_cache
from itertools import product
import math


def _exact_tree_cost(truth_table, n_vars):
    @lru_cache(maxsize=None)
    def v_star(mask_known, vals_known):
        first = None
        constant = True
        unknown_bits = [i for i in range(n_vars) if not (mask_known & (1 << i))]
        for comb in range(1 << len(unknown_bits)):
            x = vals_known
            for b_idx, var in enumerate(unknown_bits):
                if comb & (1 << b_idx):
                    x |= 1 << var
            y = truth_table[x]
            if first is None:
                first = y
            elif y != first:
                constant = False
                break
        if constant:
            return Fraction(0)
        best = None
        for var in unknown_bits:
            c0 = v_star(mask_known | (1 << var), vals_known)
            c1 = v_star(mask_known | (1 << var), vals_known | (1 << var))
            q = Fraction(1) + Fraction(1, 2) * (c0 + c1)
            if best is None or q < best:
                best = q
        return best

    q_root = {}
    for var in range(n_vars):
        c0 = v_star(1 << var, 0)
        c1 = v_star(1 << var, 1 << var)
        q_root[var] = Fraction(1) + Fraction(1, 2) * (c0 + c1)
    return v_star(0, 0), q_root


def _check_policy_preservation():
    probs = []
    for i in range(1, 5):
        tt = []
        for x in range(1 << 6):
            if ((x >> 0) & 1) == 0:
                tt.append(1)
            else:
                xi = (x >> i) & 1
                xor_others = 0
                for j in range(1, 6):
                    if j != i:
                        xor_others ^= (x >> j) & 1
                tt.append(xi & xor_others)
        probs.append(tuple(tt))

    v_opt, q_first, q_sub = [], [], []
    for idx, tt in enumerate(probs):
        v0, q0 = _exact_tree_cost(tt, 6)
        assert v0 == Fraction(5, 2)
        assert [a for a, c in q0.items() if c == v0] == [0]
        v_opt.append(v0)
        q_first.append(q0)
        sub_tt = tuple(tt[(x << 1) | 1] for x in range(1 << 5))
        vs, qs = _exact_tree_cost(sub_tt, 5)
        assert vs == Fraction(3)
        for a in range(5):
            assert qs[a] == (Fraction(3) if a == idx else Fraction(7, 2))
        q_sub.append(qs)

    assert sum(1 for m in range(1, 1 << 4) if len(set.intersection(*({i} for i in range(4) if m & (1 << i)))) > 0) == 4
    total_enc = 0
    expected_r2 = {0: Fraction(3, 16), 1: Fraction(1, 8), 2: Fraction(0)}
    for bits in (0, 1, 2):
        k = 1 << bits
        min_r1 = None
        min_r2 = None
        for enc in product(range(k), repeat=4):
            total_enc += 1
            r1 = Fraction(0)
            r2 = Fraction(0)
            for z in range(k):
                grp = [i for i in range(4) if enc[i] == z]
                if not grp:
                    continue
                r1 += min(sum(Fraction(1, 4) * (q_first[i][a1] - v_opt[i]) for i in grp) for a1 in range(6))
                r2 += min(sum(Fraction(1, 8) * (q_sub[i][a2] - Fraction(3)) for i in grp) for a2 in range(5))
            if min_r1 is None or r1 < min_r1:
                min_r1 = r1
            if min_r2 is None or r2 < min_r2:
                min_r2 = r2
        assert min_r1 == Fraction(0)
        assert min_r2 == expected_r2[bits]
    assert total_enc == 273

    xor_opt, xor_q, xor_v = [], [], []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        tt = tuple((((x >> a) & 1) ^ ((x >> b) & 1)) for x in range(1 << 3))
        v, q = _exact_tree_cost(tt, 3)
        assert v == Fraction(2)
        xor_opt.append({act for act, c in q.items() if c == v})
        xor_q.append(q)
        xor_v.append(v)
    assert len(xor_opt[0] & xor_opt[1]) == len(xor_opt[1] & xor_opt[2]) == len(xor_opt[0] & xor_opt[2]) == 1
    assert len(xor_opt[0] & xor_opt[1] & xor_opt[2]) == 0
    assert min(sum(Fraction(1, 3) * (xor_q[i][a] - xor_v[i]) for i in range(3)) for a in range(3)) == Fraction(1, 3)


def _wilson_95ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return center - half, center + half


def _mcnemar_exact_two_sided_p(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m)
    return min(1.0, 2.0 * tail)


def check(read):
    _check_policy_preservation()

    ov = read("scone_tangrams_overlap_report")
    assert ov["raw_counts"] == {"train": 4189, "dev": 199, "test": 800}
    assert ov["clean_counts"] == {"train": 4127, "dev": 199, "test_eligible": 768, "sealed_test": 640}
    assert ov["dropped"] == {"train_dev_overlap": 7, "test_train_or_dev_overlap": 29, "test_internal_duplicates": 3}
    assert ov["verified_zero_overlap_sealed_vs_train_dev"] is True
    assert ov["grader_mutation_audit"]["adversarial_mutations_tested"] == 1321
    assert ov["grader_mutation_audit"]["false_accepts"] == 0

    ps = read("scone_tangrams_paired_statistics")
    assert ps["confirmatory_kill_bar"]["headline_verdict"] == "PASS"
    assert all(ps["confirmatory_kill_bar"][k] is True for k in ps["confirmatory_kill_bar"] if k.startswith("pass_"))
    assert ps["independent_replay_exact"] == "640/640"

    expected_arms = {
        "armA": 22,
        "armB": 111,
        "armC_ind": 384,
        "armE_minus": 388,
        "armD": 427,
        "armE": 452,
        "armE_corrupt": 363,
    }
    for name, exp_k in expected_arms.items():
        row = ps["arms"][name]
        assert row["n"] == 640, f"{name} n mismatch"
        assert row["correct"] == exp_k, f"{name} correct mismatch"
        assert abs(row["em5"] - round(exp_k / 640, 4)) <= 1e-4
        lo, hi = _wilson_95ci(exp_k, 640)
        assert abs(row["wilson_95ci"][0] - lo) < 2e-4
        assert abs(row["wilson_95ci"][1] - hi) < 2e-4

    expected_pairs = {
        "E_vs_A": (433, 3),
        "E_vs_B": (346, 5),
        "E_vs_C_ind": (86, 18),
        "E_vs_C_strongest_test": (82, 18),
        "E_vs_D_last_op": (44, 19),
        "E_vs_E_corrupt_all": (103, 14),
    }
    for key, (exp_b, exp_c) in expected_pairs.items():
        comp = ps["paired_comparisons"][key]
        assert comp["memory_only_b"] == exp_b and comp["baseline_only_c"] == exp_c
        assert comp["net_episodes"] == exp_b - exp_c
        p_exact = _mcnemar_exact_two_sided_p(exp_b, exp_c)
        rel_err = abs(comp["mcnemar_exact_two_sided_p"] - p_exact) / max(p_exact, 1e-300)
        assert rel_err < 1e-10, f"McNemar mismatch on {key}"
    assert ps["paired_comparisons"]["E_vs_C_strongest_test"]["paired_bootstrap_95ci"] == [0.0703, 0.1297]
    assert ps["paired_comparisons"]["E_vs_E_minus_shared"]["paired_bootstrap_95ci"] == [0.0703, 0.1297]
    assert ps["paired_comparisons"]["E_vs_D_last_op"]["paired_bootstrap_95ci"] == [0.0156, 0.0625]

    el = ps["corrupted_history_eligible_subset"]
    assert el["n_eligible"] == 183
    assert el["clean_correct"] == 111 and el["corrupt_correct"] == 22
    ec = el["comparison"]
    assert ec["memory_only_b"] == 103 and ec["baseline_only_c"] == 14
    p_el = _mcnemar_exact_two_sided_p(103, 14)
    assert abs(ec["mcnemar_exact_two_sided_p"] - p_el) / p_el < 1e-10

    sd = ps["secondary_diagnostics"]
    expected_sd = {
        "no_reinsertion": (208, 147, 157, 162, 149),
        "revisited_prior_state": (267, 160, 197, 207, 154),
        "any_reinsertion": (432, 237, 270, 290, 214),
        "multiple_outstanding_deletions": (142, 49, 67, 81, 18),
        "non_latest_reinsertion": (85, 27, 31, 44, 9),
    }
    for key, (n, c_k, d_k, e_k, ep_k) in expected_sd.items():
        r = sd[key]
        assert (r["n"], r["armC_ind"], r["armD"], r["armE"], r["armE_corrupt"]) == (n, c_k, d_k, e_k, ep_k)

    t1 = read("t1_c20_v8_3seed_s101_s303")
    assert t1["verdict"] == "PASS"
    assert t1["passing_seeds"] == [202, 303]
    assert abs(t1["seeds"]["s101"]["provenance"]["sp_auth_b"][0] - 2.6681) < 1e-3
    assert abs(t1["seeds"]["s202"]["provenance"]["sp_auth_b"][0] - 2.5613) < 1e-3
    assert abs(t1["seeds"]["s303"]["provenance"]["sp_auth_b"][0] - 2.4225) < 1e-3
    assert t1["seeds"]["s101"]["full_50257_vocab_evals"]["c16_8worlds"] == "0/8"
    assert t1["seeds"]["s101"]["full_50257_vocab_evals"]["c18_complete"] == "0/4"
    for sk in ("s101", "s202", "s303"):
        d4 = t1["seeds"][sk]["full_50257_vocab_evals"]["zeroshot_depth4"]
        assert d4["total"] == "32/32" and d4["depth4_nested_4x_push_4x_rb_disable_stack_exact"] == "0/16"
        assert t1["seeds"][sk]["prose_silence"]["prose_sp_ops"] == 0

    t2b = read("t2_twospeed_statemembench_setb_oneshot_t4")
    assert t2b["verdict"] == "KILL" and t2b["split"] == "set_b"
    assert t2b["strict_grader_v3_audit"]["inline_foil_false_positives"] == 0
    arms_b = t2b["arms"]
    assert arms_b["armA_prompt_only_gpu_llm"]["strict_v3"]["gold"] == 8
    assert arms_b["armD_twospeed_fast_tx_plus_gated_neural_compiler"]["strict_v3"]["gold"] == 10
    assert arms_b["armD_twospeed_fast_tx_plus_gated_neural_compiler"]["by_mode"]["status"]["gold"] == 0

    t3 = read("t3_gpu_consequence_spike_graph_16k_t4")
    g16 = t3["grid_16384"]
    assert g16["silent_lesson_trials"]["Arm2_naive_present_output_memo_corruptions"] == 12
    assert g16["silent_lesson_trials"]["Arm4_weightspace_fp16_corruptions"] == 0
    assert g16["arms"]["Arm2_naive_present_output_memo"]["output_mismatches_vs_arm0"] == 11470
    assert abs(g16["silicon_zero_dispatch"]["speedups"]["Arm4_weightspace_fp16_vs_Arm0_dense_x"] - 20.271) < 0.01
    assert abs(t3["grid_1536"]["silicon_zero_dispatch"]["speedups"]["Arm4_weightspace_fp16_vs_Arm0_dense_x"] - 35.389) < 0.01
    assert t3["verdict"] == "KILL"
    assert abs(g16["silicon_zero_dispatch"]["speedups"]["Arm4_native_cuda_vs_Arm0_dense_x"] - 18.9) < 0.05
    v16 = t3["verifier_1ft_16384_hamming_secded"]
    assert (v16["state_bytes"], v16["total_queries_hamming_secded"]) == (64, 523)
    assert (v16["data_faults_tested"], v16["parity_faults_tested"], v16["clean_cases_tested"], v16["n_batch"], v16["recovered_exact"]) == (512, 10, 18, 540, 540)

    t4 = read("t4_spin4_crossover_and_twospeed_comb127_t4")
    c1023 = t4["part_b_twospeed_a5_comb127"]["summary"]["comb1023"]
    assert c1023["twospeed_clean_min"] == 1.0 and c1023["single_bit_recovery_min"] == 1.0

    t4b = read("t4b_triton_spin4_crossover_t4")
    assert t4b["verdict"] == "PASS"
    assert abs(t4b["crossover"]["Spin4_Triton_Fused_L_par_star_interpolated"] - 219.68) < 0.05
    expected_t4b = {
        "L64": (2.05, 1.68, 27.66, 48.75),
        "L256": (2.66, 2.73, 46.81, 139.20),
        "L1024": (5.50, 5.89, 54.16, 559.06),
        "L4096": (22.69, 22.44, 276.11, 5641.64),
        "L8192": (59.40, 52.49, 588.49, None),
    }
    for lk, (tr, gr, ref, pth) in expected_t4b.items():
        row = t4b["latency_by_len"][lk]
        assert abs(row["Spin4_Triton_Fused"]["total_ms"] - tr) < 0.01
        assert abs(row["CausalGRU1L"]["total_ms"] - gr) < 0.01
        assert abs(row["Spin4_PyTorch_Ref"]["total_ms"] - ref) < 0.01
        if pth is None:
            assert row["PaTH_H2"] is None
        else:
            assert abs(row["PaTH_H2"]["total_ms"] - pth) < 0.01
    assert abs(t4b["latency_by_len"]["L4096"]["triton_speedup_vs_path_x"] - 248.6288) < 0.02

    t5 = read("t5_unsup_ecc_factorizer_t4")
    assert t5["part_a_verdict"] == "PASS" and t5["part_b_verdict"] == "KILL"

    shipped = read("shipped_gpt2_tiny_3seed_6arms")
    assert len(shipped["seeds"]) == 3
    for row in shipped["seeds"]:
        assert row["ckpt_bytes"] == 4104016
        gc = row["gate_confidence"]
        assert gc["rb_ready"] and gc["rel_ready"]
        assert gc["push_c"] >= 0.50 and gc["rb_c"] >= 0.50 and gc["rel_c"] >= 0.50
        assert row["max_chunk_vs_normal_logit_diff"] < 1e-4
        assert row["max_chunk_vs_normal_logit_diff_flen64"] < 1e-4
        for key in ("arms", "arms_flen64"):
            a = row[key]
            for m in ("normal", "normal_chunked", "swap_S0_only"):
                assert a[m] == {"live": 16, "rollback": 16, "release": 16, "overwrite": 16, "complete": 16}
            assert a["corrupt_saved_frames_only"] == {"live": 16, "rollback": 0, "release": 16, "overwrite": 16, "complete": 0}
            assert a["permute_occupied_payloads"]["rollback"] == 0 and a["permute_occupied_payloads"]["complete"] == 0
            assert a["clear_every_16"]["rollback"] == 0 and a["clear_every_16"]["complete"] == 0
        for nkey in ("nested_release", "nested_release_flen64"):
            nr = row[nkey]
            assert nr["nested_live"] == 16 and nr["live_after_release"] == 16
            assert nr["direct_inner_rollback"] == 16
            assert nr["rollback_after_inner_release"] == 16
            assert nr["delayed_release_then_rollback"] == 16
            assert nr["max_p_rel"] >= 0.90
        pr = row["prose_wt103_2048"]
        assert pr["n_tokens"] == 2048 and pr["prose_sp_ops_gt_1e3"] == 0 and pr["prose_hold_min"] == 1.0 and pr["prose_tx_write_skip_pct"] >= 99.5

    m18 = read("c20_v8_18m_3seed_6arms")
    assert m18["window"] == 64 and m18["filler1_tokens"] == 93 and m18["period"] == 16
    assert set(m18["seeds"]) == {"s101", "s202", "s303"}
    tot_perm = {"live": 0, "rollback": 0, "release": 0, "overwrite": 0, "complete": 0}
    for sk in ("s101", "s202", "s303"):
        sr = m18["seeds"][sk]
        assert sr["max_chunk_vs_normal_logit_diff"] < 1e-4
        a = sr["arms"]
        for m in ("normal", "normal_chunked", "swap_S0_only"):
            assert a[m] == {"live": 16, "rollback": 16, "release": 16, "overwrite": 16, "complete": 16}
        assert a["corrupt_saved_frames_only"] == {"live": 16, "rollback": 0, "release": 16, "overwrite": 16, "complete": 0}
        assert a["permute_occupied_payloads"] == a["clear_every_16"]
        for k in tot_perm:
            tot_perm[k] += a["permute_occupied_payloads"][k]
    assert tot_perm == {"live": 8, "rollback": 0, "release": 8, "overwrite": 8, "complete": 0}
    print("Tables 5-8 (SCONE N=640 stats recomputed, Horizon-h exact DP, 6-arm shipped 3.6M + 18M causal interventions, T1, T3, T4/T4B, T5, archived Set B) verified.")
