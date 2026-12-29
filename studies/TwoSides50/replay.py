"""Recompute finite panels on CPU and verify readings of archived results."""
from pathlib import Path
import json, sys, subprocess
assert __debug__
root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_bytes())

def replay(name):
    data = subprocess.check_output([sys.executable, "-B", name+".py"],cwd=root)
    assert data == (root/(name+".json")).read_bytes(), name
    return json.loads(data)

rows = {}
for k,name in zip("PALNG",["pocket","authority","lesson","neural","gate"]):
    data = replay(name)["experiments"]
    assert len(data)==10
    for i,r in enumerate(data,1):
        assert r["id"]==f"{k}{i:02d}" and r["question"] and r["n"]>0 and r["results"]
        rows[r["id"]] = r["results"]
    print(name, "10/10 reproduced")
assert len(rows)==50
b = replay("bridge")
assert b["table_hex"]=="0505fafa0a0afafaffcafefafacafafa"
packed = bytes.fromhex(b["table_hex"])
def winner(x):
    return (packed[x // 4] >> (2 * (x % 4))) & 3

assert winner(32) == 3 and [winner(32 ^ (1 << i)) for i in range(6)] == [3,3,2,2,2,1]
assert (winner(32 ^ 8), winner(32 ^ 8 ^ 1)) == (2,3)
assert (winner(32 ^ 4), winner(32 ^ 4 ^ 2)) == (2,0)

for t in ("toggle","assign"):
    assert [r["packed_profile_checks"] for r in b[t]] == [24576]*7
    assert [r["one_bit_deleted_bad_records"] for r in b[t]] == [2016]+[2048]*6
    assert [r["classes"] for r in b[t]] == [4,28,57,64,64,64,64]
    assert [r["unresolved"] for r in b[t][:4]] == [651,113,9,0]
    assert [r["max_bits"] for r in b[t][:4]] == [4,6,6,6]
    assert [r["sensitivity"].get("6",0) for r in b[t][:4]] == [0,16,54,64]
assert [r[2] for r in b["three_edits"]]==[[3,3],[3,3],[2,2],[3,2]]
assert b["fourth_order"]["9"] == {"missed":32,"probed":130}
assert rows["P02"]["no_triples"] == dict(score_changes=8,winner_changes=4)
assert rows["P02"]["no_penalty"] == dict(score_changes=16,winner_changes=0)
assert rows["P03"]["leak"]==rows["P04"]["erase_all"]==dict(now=140,any_future_including_now=384)
assert rows["P06"]["snapshot"]["any_future_including_now"]==3840
assert rows["P08"]["winner_only"]["any_future_including_now"]==60
assert all(rows[c]==dict(incremental_complete=144,mutant_present=144,mutant_complete=0) for c in ("A05","A06"))
assert rows["L02"]==dict(full_distance=6,deletion_distances=[5]*7)
assert rows["L06"]["stale_precision_wrong_accept"]==384
assert rows["N06"]==dict(both=980,neither=206,rollback_only=50007,release_only=7)
assert rows["N08"]["optimal_expected_success"]==b["population"]["10"]
assert round(b["population"]["9"]*100,4)==2.619
assert rows["G01"]==dict(certified_skips=468,errors=0,control_skips=2574,control_errors=222)
assert rows["G04"]["stale_errors"]==29 and rows["G08"]["distribution_changes"]==462
print("Trilogy tables matched. Extra bridge checks excluded from the count of 50.")
def saved(prefix):
    path, = (root.parent/"Unlock15").glob(prefix+"_*.json")
    return read(path)
v = saved("e01")
h = v["headline_metrics"]
assert h["zeroshot_depth4"]["total"]=="32/32" and h["zeroshot_depth4"]["nested_disable_stack"]=="0/16"
assert h["gff_both_ab"]=="16/16" and h["gff_future_max_logit_diff"]==.078563
assert v["honest_known_limits"]["seen_arith_L0"]==v["honest_known_limits"]["revocation_immunity_seen"]=="0/16"
assert sorted(round(m["results"]["L256"]["best_linear_access_acc"]*32) for m in saved("e05")["models"].values())==[6,7,8,10,32]
phase = saved("e10")["part_b_phase_shift_counterfactual"]
records = [phase[a]["gate5_raw"][s+"_swa_ring_rollback"] for s in ("without","with") for a in ("native","forced_nl_phase_shift")]
assert [[round(r[key],3) for key in ("twin_a_vs_twin_b_rb_delim_max_abs_diff","max_3way_rb_delim_diff")] for r in records]==[[4.738,10.114],[4.738,10.114],[3.735,10.979],[.418,17.045]]
d = read("../Decision/trilogy_post_death_and_unlocks_iphone15pro_receipt.json")["trilogy_post_death_demo"]
assert d["snapshot_disk_bytes"]==1316 and d["post_death_total_single_edits"]==384
assert d["certificate_b_verified_worlds"]==64 and d["gemma_unloaded_confirmed"]
assert d["post_death_64_worlds_disagreements"]==d["post_death_384_single_edits_disagreements"]==0
v4 = read("../Decision/mmlu_pro_5000_karpathy_v4_receipt.json")
domains = v4["per_domain_14"].values()
assert sum(r["n"] for r in domains)==5000
assert [sum(round(r["n"]*r[k]/100) for r in domains) for k in ("arm4_notrunc_pct","karpathy_sharp_shadow_pct","karpathy_v4_final_pct")]==[1622,1651,1675]
assert v4["truncations_at_max_len_1024"]==8 and v4["exact_cert_a_08182_early_exits"]==2365
last = v4["arms"]["karpathy_v4_final_plus_1shot_multiline_ast_python_unit"]
assert last["py_exact"]==35 and last["py_matches"]==95
print("Saved E01/E05/E10, device and benchmark summaries checked. No training, phone or benchmark inference.")
