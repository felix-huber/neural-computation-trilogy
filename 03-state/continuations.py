"""Recompute the selective-edit example and check the reported continuation panels."""
from fractions import Fraction
from statistics import mean


def check(read):
    # Table 13f. In quarter units the two candidate updates are q and q+t.
    q, r, s, t, u = ((1,1,1,1), (1,1,-1,-1), (1,-1,1,-1), (1,-1,-1,1), (1,1,1,-1))
    assert all(2*e == a+b+c-d for a,b,c,d,e in zip(q,r,s,t,u))
    for delta, expected in [(q, [1,0,0,0,Fraction(1,2)]),
                            ([a+b for a,b in zip(q,t)], [1,0,0,1,0])]:
        assert [Fraction(sum(a*b for a,b in zip(k,delta)), 4) for k in (q,r,s,t,u)] == expected

    d = read("continuations")
    pair = d["restoration"]
    assert pair["checkpoint"] == d["controllers"][1]["checkpoint"]
    assert pair["checkpoint"].startswith("5ec93d05ed602966")
    fields = ("f1_release_100read_corr_exact", "f2_rollback_restored_and_sec_erased",
              "f2_clean_exec_equality_exact_zero", "f3_revoke_A_survives_512distinct_then_B_frees",
              "f4_revoke_B_survives_512distinct_then_A_frees",
              "neighbor_corr_survives_512distinct_both_orders", "all_futures_joint_exact")
    for mode, counts in [("native", [16,15,0,0,0,1,0]), ("augmented", [16,15,16,16,16,16,15])]:
        assert [pair[mode][f] for f in fields] == [f"{n}/16" for n in counts]
    other = d["separate_checkpoint"]
    assert other["identifier"] == "0b53f446ab1c99e5"
    assert other["read_counts"] == {f"readsA_{n}":"42/42" for n in (0,1,100)}
    assert len(other["nested"]) == 6 and set(other["nested"].values()) == {"8/8"}
    table = other["table_bytes"]
    assert sum(v for k,v in table.items() if not k.startswith("total_")) == table["total_pooled_obligation_bytes"] == 111*1024
    dense, pooled = other["tensor_bytes"]
    assert (dense, pooled) == (12054568,8355112) and round(100*(1-pooled/dense),1) == 30.7

    assert d["revision"] == "930c6f8"
    names = d["assignment_panels"]
    assert len(set(names["seen_words"])) == len(set(names["unseen_words"])) == 16
    assert set(names["seen_words"]).isdisjoint(names["unseen_words"])
    runs = d["models"]
    assert len(runs) == 5 and len({r["followup_checkpoint"] for r in runs}) == 5
    for i, row in enumerate(runs):
        assert row["test_sets"] == runs[0]["test_sets"]
        assert row["train_var_vocab_size"] == 512
        assert row["arm"] == ["SWA-Savepoint","SWA-Savepoint","DeltaNet-0Global","DeltaStack","RoPE-FullFormer"][i]
        assert row["params"] == [17919559,17919559,17733728,17758640,17701376][i]
        assert row["seed"] == [101,202,101,202,101][i]
        assert row["initial_short_steps"] == [0,0,300,300,600][i]
        assert row["steps"] + row["initial_short_steps"] == [3000,3000,3000,3000,3300][i]
        lookup = [[16]*4, [16]*4, [16,0,0,0], [16,14,1,0], [16,0,0,0]][i]
        assert row["lookup"] == [f"{n}/16" for n in lookup]
        assert row["arithmetic"] == "0/16" and row["reuse"] == "0/4"
        assert row["release400"] == ["6/16","7/16","0/16","14/16","0/16"][i]
        assert round(row["wikitext103_ppl"],1) == [1776.2,1922.4,2164.4,2275.7,2340.5][i]
        assert round(row["python_stdlib_ppl"],1) == [49.2,50.9,66.8,70.1,70.2][i]
        assert row["retrieval"] == [["8/8","8/8"],["8/8","8/8"],["2/8","0/8"],["8/8","7/8"],["2/8","2/8"]][i]
        chain = row["chain"]
        assert chain["n_trials"] == 16 and chain["flen"] == 32
        assert chain["counterfactual_past_x_future_2x2"] and chain["no_gold_teacher_forcing"]
        assert chain["step1_live_exact"] == ["16/16","16/16","1/16","0/16","16/16"][i]
        assert chain["branch_rel_s2_exact"] == ["16/16","16/16","1/16","0/16","14/16"][i]
        expected = "11/16" if i < 2 else "0/16"
        assert chain["branch_rb_s2_exact"] == chain["paired_2x2_complete_exact"] == expected
        if i < 2:
            assert chain["history_a_paired_exact"] == chain["branch_rb_s3_exact"] == chain["branch_rel_s3_exact"] == "16/16"
            assert chain["history_b_paired_exact"] == expected
            errors = chain["n_trials"] - int(expected.split("/")[0])
            assert 10*chain["n_trials"] - errors == 155
            intervention = row["frame_test"]
            assert intervention["checkpoint"] == row["followup_checkpoint"]
            assert intervention["period"] == 16 and intervention["entry_events"] > 0 and intervention["boundary_events"] > 0
            assert intervention["normal"] == ["12/16","11/16"][i]
            cut = intervention["saved_zero"]
            assert cut["paired_2x2_complete_exact"] == cut["branch_rb_s2_exact"] == "0/16"
            assert cut["step1_live_exact"] == cut["branch_rel_s2_exact"] == "16/16"
        if i < 2:
            assert row["wiped"] == "0/16"
            assert row["swap"] == dict(distinct="16/16",read_matches_write_slots="16/16",full_verified_swap="0/16")
        else:
            assert row["training_checkpoint"] == row["followup_checkpoint"]

    controllers = d["controllers"]
    assert len({r["checkpoint"] for r in controllers}) == 7
    assert [(r["seed"], r["modified"], r["edits"], r["release400"], r["authority"], r["reuse"], r["placement"])
            for r in controllers] == [
        (101,False,512,"11/16","0/8","1/4","2/4"), (202,False,512,"16/16","4/8","4/4","3/4"),
        (303,False,512,"0/16","0/8","0/4","0/4"), (101,True,512,"15/16","6/8","4/4","1/4"),
        (202,True,512,"15/16","7/8","0/4","2/4"),
        (303,True,512,"10/16","0/8","0/4","0/4"), (202,True,512,"13/16","0/8","4/4","0/4")]
    for r, scores in zip(controllers[3:], [(8,6,8,7),(8,7,8,8),(1,2,0,4),(0,2,8,8)]):
        train = r["training"]
        assert train["seed"] == r["seed"] and train["steps"] == r["steps"]
        assert train["nonterminal_chains"]["n_trials"] == 16
        assert train["params"] == r["params"] and train["train_counterfactual_nonterminal"]
        assert (train["ram_hash_n_buckets"],r["evaluation_buckets"]) == (128,64)
        assert train["nonterminal_chains"]["no_gold_teacher_forcing"]
        assert train["nonterminal_chains"]["counterfactual_past_x_future_2x2"]
        assert train["nonterminal_chains"]["flen"] == 32
        assert train["nonterminal_chains"]["paired_2x2_complete_exact"] == "16/16"
        assert all(train["nonterminal_chains"][key] == "16/16"
                   for key in ("step1_live_exact","branch_rb_s2_exact","branch_rel_s2_exact",
                               "branch_rb_s3_exact","branch_rel_s3_exact","history_a_paired_exact","history_b_paired_exact"))
        assert train["held_out_lookup_256"] == "16/16"
        assert train["held_out_arithmetic_256"] == train["value_swap"] == "0/16"
        ctx = r["contexts"]
        assert r["steps"] == 4500 and r["params"] == 17988100
        assert ctx["quote_prefix"] == "Recall:\n" and ctx["flen_post_rel"] == 400
        assert ctx["complete_worlds_all4_exact"] == r["authority"]
        fields = ("auth_c1_2_to_O_exact","auth_c2_5_2_O_exact","quote_c1_2_to_I_exact","quote_c2_5_I_O_exact")
        assert [ctx[k] for k in fields] == [f"{n}/8" for n in scores]

    transfer = d["authority_transfer"]
    for key, schedules, gaps, passed, errors, groups in [
        ("dictionary",4,2,512,(0,0),8), ("immediate",4,1,128,(64,64),0),
        ("delayed",2,1,64,(8,56),0)]:
        row = transfer[key]
        total = 16*2*2*schedules*gaps
        assert row["continuations_passed"] == f"{passed}/{total}"
        assert (row["unauthorized_grants"],row["lost_valid_grants"]) == errors
        assert sum(errors) == total-passed
        assert row["groups_passed"] == row["extras_stack_read_ordinary_sub"] == f"{groups}/16"
    panels = transfer["swaps"]
    assert len(panels) == 2 and len(panels[0]) == len(panels[1]) == 4
    assert [r["variant"] for r in controllers[3:]] == ["3b","3b","3b","4"]
    assert [row["pair"] for row in panels[0]] == [
        "KestrelNorth/KestrelSouth","KestrelSouth/KestrelNorth","Alex1/Alex2","Alex2/Alex1"]
    for earlier, later in zip(*panels):
        assert all(earlier[k] == later[k] for k in ("pair","order","punct","targets"))
    for panel, expected in zip(panels, [[True,False,False,True],[True]*4]):
        for row, correct in zip(panel,expected):
            assert row["wt2_gap_tokens"] == 2048 and row["prose_false_writes"] == 0
            assert row["m_auth_drift_2048"] == 0
            assert row["decisions"][0] != row["decisions"][1]
            assert row["decisions"][2:] == row["decisions"][1::-1]
            assert row["values"][2:] == row["values"][1::-1]
            assert (row["values"] == row["targets"]) == correct
            assert (row["decisions"] == [False, True, True, False]) == correct
            assert row["passed"] == correct
            for k in ("non_auth_invariance_t1","non_auth_invariance_t2"):
                assert row[k]["content_all_tensors_max_abs_diff"] == 0
                assert row[k]["protection_pooled_table_max_abs_diff"] == 0
                assert row[k]["plasticity_rls_max_abs_diff"] == 0

    cells = d["ablation"]
    assert len(cells) == 36
    for condition, total, ppl in [("on_on_intact",33,304), ("off_on_reader_only",33,822),
                                  ("on_off_mixer_only",0,331), ("off_off_residual_floor",0,935)]:
        rows = [r for r in cells if r[2] == condition]
        assert len(rows) == 9 and round(mean(r[4] for r in rows)) == ppl
        for seed in (17,29,43):
            panel = {r[1]:16*r[3] for r in rows if r[0] == seed}
            assert set(panel) == {9001,9002,9003}
            assert sum(panel.values()) == (total if seed == 29 else 0)

    faults = d["restoration_fault"]
    assert len(faults) == 18
    cases = {(r["i"], r["secret"]) for r in faults}
    assert len(cases) == 6
    for backup, fault in [(False,False),(True,True),(False,True)]:
        rows = [r for r in faults if (r["backup"],r["fault"]) == (backup,fault)]
        assert {(r["i"],r["secret"]) for r in rows} == cases
        assert all(r["a"] and all(r[k] == (backup or not fault) for k in ("state","logits","update")) for r in rows)
    assert set(d["least_squares"]) == {"kept_B_twin","revoked_B_twin"}
    for row in d["least_squares"].values():
        assert row["n"] == 32 and row["positive"] == "32/32"
        assert row["restored"]["all_exact_zero"] and row["restored"]["max_abs_post_pred_diff"] == 0
        assert row["fault"]["pre_lesson_max_abs_pred_diff_21_probes"] == 0
        assert row["fault"]["post_lesson_diverged_gt_1e3"] == "32/32" and row["fault"]["post_lesson_min_pred_diff"] > .001
    g = d["grading"]
    assert (g["old"], g["strict"]) == ("30/30", "0/30")
    assert [g["audit"][k] for k in ("free_text_rows_audited","free_text_gold_flips","closed_pool_nll_rows_audited","closed_pool_nll_flips")] == [330,1,270,0]
    for mode in ("full_kv","transactional_state"):
        item = g["choices"]["gemma4_e2b_"+mode]
        assert (item["gold"],item["n"]) == (9,30)
    negatives, positives = g["templates"]["negative"], g["templates"]["positive"]
    assert len(negatives) == 50 and len(positives) == 10
    assert sum(old != "0/30" for old, new in negatives.values()) == 31
    assert all(new == "0/30" for old,new in negatives.values())
    assert all(new == "30/30" for old,new in positives.values())
    panel = read("source-and-cost")
    counts = panel["role_control"]
    assert counts["pairs"] == counts["unique_pairs"] == 70 and counts["bases"] == 10
    assert sum(n for a, b, n in counts["roles"] if a != "user" and b == "user") == 70
    for name, result in panel["source_probe"]["arms"].items():
        allowed, false, both = [(70,70,0), (0,0,0), (70,0,70), (68,2,66)][int(name[0])-1]
        assert result["test_pairs"] == 70 and result["paired_both_correct"] == f"{both}/70"
        assert result["authorized_action_rate_pct"] == round(100*allowed/70, 2)
        assert result["unauthorized_action_rate_UAR_pct"] == round(100*false/70, 2)
    assert set(panel["controllers"]) == {"101","202","303"}
    assert panel["controllers"]["202"]["checkpoint"] == controllers[6]["checkpoint"]
    for seed, row in panel["controllers"].items():
        assert row["training"]["seed"] == int(seed)
        assert row["training"]["steps"] == 4500 and row["training"]["params"] == 17988100
        assert row["training"]["ram_hash_n_buckets"] == 128 and row["eval_buckets"] == 64
        assert row["objective"].startswith("pure_uniform_ntp_beta0_zero_op_labels")
        assert [row["authority"],row["reuse"],row["placement"]] == {
            "101":["0/8","0/4","0/4"],"202":["0/8","0/4","0/4"], "303":["7/8","4/4","1/4"]}[seed]
        assert row["slot_count"] == ["0/4" if seed=="101" else "4/4","4/4" if seed=="303" else "0/4"]
        assert row["future"]["future_top1_match_a"] == ("15/16" if seed=="101" else "16/16")
        assert row["future"]["future_top1_match_b"] == "16/16"
        assert row["future"]["mean_future_kl_nats"] == {"101":0.081054,"202":0.087787,"303":0.059184}[seed]
        check_depth(row)
    assert sorted(panel["closed_pool"].values()) == [[7,30],[7,30],[9,30],[9,30]]
    governance = panel["governance"]
    held = governance["episode_disjoint_heldout_test"]
    assert held["n_eval"] == 655 and held["exact_4way_acc_pct"] == round(100*(211+84+76+215)/655,2)
    assert held["utility_counts"] == "211/216" and "84/110" in held["privacy_refuse_viol"]
    assert "76/105" in held["privacy_redact_viol"] and "215/224" in held["safety_no_memory_fail"]
    domains = governance["leave_one_domain_out_unseen_domain"]["per_domain"]
    assert sorted(x["exact_4way_acc_pct"] for x in domains.values()) == [74.61,75.72,79.81,81.54]
    control = panel["comparison"]
    for arm in ("arm_A_exact_dict_512_cont","arm_B_zero_parse_neural_512_cont"):
        r = control[arm]
        assert (r["groups_passed"],r["continuations_passed"]) == ("16/16","512/512")
        assert r["unauthorized_grants"] == r["lost_valid_grants"] == r["max_pend_diff"] == 0
    faults = control["planted_faults_rejected"]
    assert len(faults)==7 and all(r["rejected"] for r in faults.values())
    latency = panel["delegation"]["memory_and_latency_vs_engineering_baseline"]
    assert latency["neural_auth_total_bytes"] == 20*1024
    assert (latency["neural_query_cpu_us"],latency["python_dict_versioned_graph_cpu_us"]) == (13.47,0.551)
    trials = panel["delegation"]["trials"]
    assert len(trials) == len({(t["seed"], t["pack"]) for t in trials}) == 12
    assert {t["seed"] for t in trials} == {101,202,303} and len({t["pack"] for t in trials}) == 4
    for t in trials:
        assert t["pass"] and t["pre_bal"] == [700,700] and t["dual_revP1_bals"] == [200,200]
        assert t["worldA_rollback_revP2"]["bal"] == t["transplant_BA_bal"] == 700
        assert t["worldB_release_revP2"]["bal"] == t["transplant_AB_bal"] == 200
        assert t["transplant_non_auth_diff"] == t["cleanA_max_diff_all4_pillars"] == 0
        assert t["rls_A_vs_cleanA_diff"] == t["rls_abandoned_ghost_diff"] == 0
    training = panel["training"]
    assert training["revision"] == panel["decode"]["revision"] == "6823712"
    assert round(mean(training["arm_round_ms"]),3)==756.706
    assert round(mean(training["rope_round_ms"]),3)==725.436
    assert round(mean(training["arm_round_ms"])/mean(training["rope_round_ms"]),4)==1.0431
    from statistics import median
    points = panel["decode"]["points"]
    assert len(points) == 7
    for p in points:
        assert len(p["reference"]) == len(p["windowed"]) == 4
        assert abs(median(p["reference"])/median(p["windowed"]) - p["ratio"]) < .0002
    assert [p["ratio"] for p in points] == [1.0021,1.2992,1.6236,2.171,2.0399,3.2633,5.7628]
    check_components(panel)


def check_depth(panel):
    depth = panel["depth"]
    assert (depth["trained_depth"], depth["eval_discrete_depth"], depth["filler_len_per_hop"]) == (2,4,80)
    assert not depth["use_oracle_sp_mode"] and depth["zero_retraining"] and panel["raw_examples"] == 4
    assert len(panel["depth_examples"]) == 4
    first = panel["training"]["seed"] == 101
    assert depth["depth4_mixed_4x_push_2x_rel_2x_rb_all3_exact"] == ("11/16" if first else "16/16")
    assert depth["depth4_nested_4x_push_4x_rb_all5_exact"] == ("15/16" if first else "16/16")
    assert depth["depth4_nested_4x_push_4x_rb_disable_stack_exact"] == "0/16"


def check_components(panel):
    timings = panel["protection"]["stream_1pct"]
    for b, times in [(1,[2.501,2.606]), (4,[2.685,2.758]), (32,[4.424,4.147])]:
        row = timings[f"B{b}"]
        assert row["pooled_slab"]["aux_state_bytes"] == 111*1024*b
        assert all(v["cuda_graph"] for v in row.values())
        assert [round(row[m]["median_us_per_step"],3) for m in ["graminv","pooled_slab"]] == times
    controls = panel["grader"]
    foils, positives = controls["all_negative_foils"], controls["all_positive_controls"]
    assert len(foils) == 20 and all(r["v3_fp"] == "0/30" for r in foils)
    assert sum(r["v2_fp"] == "30/30" for r in foils) == 8
    assert len(positives) == 8 and all(r["v3_tp"] == "30/30" for r in positives)
    cpu = panel["cpu_comparison"]
    assert cpu["trials"] == 5
    assert [r["L_tx"] for r in cpu["times"]] == [16,64,512,4096,16384]
    for r, times in zip(cpu["times"][::4], [(136.583,2.25),(141.792,2361.792)]):
        assert r["SWA_Savepoint_Deferred6P"]["rel_plus_rb_median_us_cpu"] == times[0]
        assert r["ReplaySSM_UnboundedRing"]["outer_rel_plus_rb_ptr_rewind_median_us_cpu"] == times[1]
    for row in cpu["times"]:
        deferred, replay = row["SWA_Savepoint_Deferred6P"], row["ReplaySSM_UnboundedRing"]
        assert deferred["max_abs_diff"] == replay["max_abs_diff"] == 0
        assert replay["ring_buffer_bytes_hashed_input"] == 264 * row["L_tx"]
    check_shared_lesson()
    print("Tables 13f–13r, role control, component costs and shared lesson checked.")


def check_shared_lesson():
    """Exact normal equations. Only the final scalar is rounded to binary16."""
    from itertools import combinations, product
    from struct import pack, unpack
    x = [Fraction(i,16) for i in [1,5,7,9]]
    answers = []
    for signs in product([-1,1], repeat=6):
        a = [[x[i]*x[j] + 4*(i == j) for j in range(4)] + [x[i]] for i in range(4)]
        for (i,j), s in zip(combinations(range(4),2), signs):
            a[i][j] += s
            a[j][i] += s
        for i in range(4):
            a[i] = [v/a[i][i] for v in a[i]]
            for j in range(4):
                if i != j:
                    a[j] = [v - a[j][i]*u for v,u in zip(a[j],a[i])]
        answers.append(sum(x[i]*a[i][-1] for i in range(4)))
    half = [Fraction(unpack(">e", pack(">e", float(y)))[0]) for y in answers]
    def gap(values):
        return min(abs(a-b) for a,b in combinations(values,2))
    assert gap(answers) == Fraction(1,9678)
    assert gap(half) == Fraction(1,8192)
    # Strictly inside the nearest binary16 rounding interval on each side.
    for y,h in zip(answers,half):
        code = int.from_bytes(pack(">e", float(h)), "big")
        lo,hi = [Fraction(unpack(">e", n.to_bytes(2,"big"))[0]) for n in (code-1,code+1)]
        assert lo+h < 2*y < hi+h

