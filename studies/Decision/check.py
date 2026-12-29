"""Recompute the archived comparisons used in sections 31–32, without inference."""
import json
from pathlib import Path

assert __debug__
here = Path(__file__).resolve().parent


def read(pattern, directory=here.parent / "Unlock15"):
    path, = directory.glob(pattern + "*.json")
    return json.loads(path.read_text())


e = read("e10")["part_b_phase_shift_counterfactual"]
rows = []
for arm in ("native", "forced_nl_phase_shift"):
    twins, future = (e[arm][key]["with_swa_ring_rollback"] for key in ("gate5_raw", "gate1_raw"))
    rows.append([twins[k + "_rb_delim_max_abs_diff"] for k in
                 ("twin_a_vs_twin_b", "twin_a_vs_clean", "twin_b_vs_clean")] +
                [future["future_kl_gap0"], future["future_top1_match_gap0"]])
assert rows == [[3.73458004, 10.97864342, 10.11688137, .86216216, .616071],
                [.41819122, 17.0446949, 17.02679062, 1.66516124, .571429]]
assert round(rows[0][0]/rows[1][0], 2) == 8.93
print("E10 matched ring, A/B, A/clean, B/clean, future KL, top one", rows)

full = read("l4*full")
assert full["ckpt_sha256"] == read("e01")["provenance"]["ckpt_sha256"]
assert full["cycle18_same_writes_different_savepoints_dare"]["complete_pairs_all_exact"] == "4/4"
depth = read("l4*depth")
assert (depth["trained_depth"], depth["eval_discrete_depth"], len(depth["trials"])) == (2,4,4)
assert not depth["use_oracle_sp_mode"]
assert depth["depth4_nested_4x_push_4x_rb_all5_exact"] == "16/16"
assert depth["depth4_nested_4x_push_4x_rb_disable_stack_exact"] == "0/16"
assert depth["depth4_mixed_4x_push_2x_rel_2x_rb_all3_exact"] == "16/16"
access = sorted(m["results"]["L256"]["best_linear_access_acc"] for m in read("e05")["models"].values())
assert access == [.1875, .2188, .25, .3125, 1.]
assert [a["strict_v3_free_text"]["gold"] for a in read("e08b")["arms"].values()] == [6,5,6,17]
print("V8 depth panel, four example traces, E5 linear access", access, "E8b Set A checked")

audit = read("e14")["composition_audit_bound_verification"]
total = tight = 0
for row in audit["pareto_table"]:
    for q, point in row["by_q"].items():
        m, b, q = row["m"], point["b_min_bits"], int(q)
        assert b == (m // (q + 1)).bit_length()
        assert point["q_min_at_b"] == (m >> b)
        total += 1
        tight += b > 0
assert (total, tight) == (72, 47)
e15 = read("e15")
single = e15["single_probe_x_1_5_7_9_over_16"]["by_precision"]
assert [single[f]["distinct_of_64"] for f in ("fp16","bf16","fp8_e4m3","fp8_e5m2")] == [64,56,15,8]
distances = e15["ecc_4t_plus_3_by_precision"]
for fmt in ("fp16", "bf16", "fp8_e4m3"):
    for t in (1, 2):
        assert distances[fmt]["panels_4t_plus_3"][str(t)]["achieved_min_hamming"] >= 2*t+1
print("E14 frontier", total, tight, "E15 separation checked")

phone = read("trilogy", here)
test = phone["trilogy_post_death_demo"]
assert [test[k] for k in ("snapshot_disk_bytes", "certificate_b_verified_worlds",
        "post_death_total_single_edits", "post_death_64_worlds_disagreements",
        "post_death_384_single_edits_disagreements")] == [1316,64,384,0,0]
faults = phone["unlocks_verified_on_device"]
assert [faults["soft_margin_p7_2fault_"+k] for k in ("recovered","total","silent_accepts")] == [293,300,0]
kv = read("engram_kv90", here)["spike13_kv90_matrix"]
assert len(kv) == 8 and all(x["needle_exact"] for x in kv)
selected = {x["mode"]:(x["kv_bytes"],round(x["decode_tok_per_sec"],2)) for x in kv if x["prompt_tokens"]==3135}
assert selected == {"bf16Hybrid":(25595904,17.71), "quantized4Bit":(11720832,16.51),
                    "quantized3Bit":(10514304,16.08), "rotatedVarianceNormalizedK4V2":(10647552,8.87)}
print("Phone aggregate fields checked, process death untested", selected)

base, old, new = (read("mmlu*" + name, here) for name in ("uni","ext","kar"))
scores = lambda run: [a["correct"] for a in run["arms"].values()]
assert (scores(base)[0], scores(base)[3]) == (1301,1580)
assert scores(old) == [1580,1606,1621,1628]
assert scores(new) == [1622,1651,1675]
_, shadow, py = new["arms"].values()
assert (new["truncations_at_max_len_1024"],new["exact_cert_a_08182_early_exits"]) == (8,2365)
assert base["total_questions"] - 2365 - shadow["sharp_escalated"] == 1018
assert (py["py_attempted"],py["py_matches"],py["py_exact"]) == (928,95,35)
print("Same 5000 questions",scores(old),scores(new),"1018 additional skips")
