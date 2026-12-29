"""Check the published counts from local evidence. No network or training."""
import ast
import json
import math
import statistics
from itertools import product
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O so that checks execute.")

root = Path(__file__).resolve().parent / "evidence"


def read(pattern):
    path, = root.glob(pattern + ".json")
    return json.loads(path.read_text())


def score(s, n=16):
    x, total = map(int, s.split("/"))
    assert total == n and 0 <= x <= total
    return x


def observations(history):
    live, *stack = history
    out = [live]
    for _ in range(3):
        if not stack:
            out.append("underflow")
            break
        live = stack.pop(0)
        out.append(live)
    return tuple(out)


states = [h for j in range(1, 4) for h in product((0, 1), repeat=j)]
assert len({observations(h) for h in states}) == 14
assert len({observations(h) for h in states if len(h) == 3}) == 8
for saved in (17, 19):
    assert observations((21, saved))[:2] == (21, saved)
print("Binary states at depth two: 8. Across depths: 14. PPL increase %.6f%%" %
      (100 * (2**(1 / 4096) - 1)))

for i, version in enumerate(["c72473f", "cd8439d"]):
    data = read("stateformer_15m_" + version + "*")
    run, = data["runs"]
    assert len(set(data["seen_words"])) == len(set(data["unseen_words"])) == 16
    assert set(data["seen_words"]).isdisjoint(data["unseen_words"])
    assert data["train_var_vocab_size"] == (16, 512)[i]
    assert (run["params"], run["state_bytes"], run["seed"]) == (17723821, 266184, 101)
    assert (run["steps"], run["scored_tokens_total"], run["ram_protect_warmup_eff_steps"]) == (
        (2500, 4750073, 1000), (3000, 5706838, 1200))[i]
    assert (run["lm_frac"], run["lr"], run["train_topk"]) == (0.5, 0.0015, 0)
    assert [round(run[k + "_ppl"], 2) for k in ("wikitext103", "python_stdlib")] == (
        [459.19, 57.52], [507.72, 62.47])[i]
    for j, panel in enumerate(["seen", "unseen"]):
        answers = [score(run[panel + "_" + task][length]["paired_both_grp"])
                   for task in ("lookup", "arith") for length in ("L0", "L256")]
        assert answers == [[16, 16, 16, 15], [0, 3, 0, 0],
                           [16, 16, 16, 16], [16, 16, 16, 13]][2*i+j]
        swap = run["verified_swap_" + panel]
        stored = [score(swap[k]) for k in ("intersect_distinct_aligned_occ_v_ok",
                                            "clean_arith_all3", "full_verified_swap")]
        assert stored == [[16, 15, 15], [16, 0, 0], [16, 5, 2], [16, 4, 1]][2*i+j]
        assert swap["max_v_err"] < 1e-4
        if i:
            assert score(run["quote_immunity_" + panel]["paired_all4_exact"]) == 16-j
        print(version, panel, "ordinary", answers, "storage, arithmetic, exchange", stored)
    for task in ("lookup", "arith"):
        wipe = run["wiped_seen_" + task + "_maxL"]
        assert wipe["wipe_mode"] == "enabled_reader_zeroed_bank" and wipe["reader_steps"] > 0
        assert score(wipe["paired_both_grp"]) == 0
    curve = run["overwrite_capacity_curve"]
    counts = []
    for n in (0, 4, 16, 64, 256, 512):
        row = curve["N" + str(n)]
        assert row["n_variants_per_group"] == 9
        assert row["post_filler_len"] == (96 if n >= 16 else 0)
        assert score(row["reversed_endings_paired_exact"]) == 16
        assert row["nested_2frame_inner_exact"] == row["joint_all_variants_exact"]
        counts.append(score(row["joint_all_variants_exact"]))
    assert counts == ([16, 16, 1, 1, 2, 1], [16, 16, 9, 6, 9, 7])[i]
    print(version, "nine variants", counts)

hold = read("n16_s0_open*")
limit = read("n16_rb_cutoff*")
assert hold["model_meta"]["ckpt_sha256"] == limit["model_meta"]["ckpt_sha256"]
assert all(x["unmodified_forward_parity_max_err"] < 2e-5 for x in (hold, limit))
rows = hold["trials"]
assert [t["trial_idx"] for t in rows] == list(range(16))
assert sum(t["unmodified_pred"] == t["gold"] for t in rows) == 1
assert sum(t["unmodified_pred"] == t["outer_truth"] != t["gold"] for t in rows) == 15
assert all(t["force_hold_filler_pred"] == t["gold"] for t in rows)
assert all(t["filler_span"][1] - t["filler_span"][0] == 98 for t in rows)
print("Paired hold intervention recovered 15 reads.")
for corpus, expected in zip(("orig_wt103", "fresh_wt103", "fresh_python"),
                            [(1, 16, 55, 5, 4), (0, 16, 72, 4, 0), (2, 16, 87, 32, 1)]):
    before, after = [limit["results"][condition][corpus + "_n16_f96"]["S0_open_f96"]["trials"]
                     for condition in ("before_unmodified", "after_rb_cutoff_3.0")]
    for panel in (before, after):
        for key in ("trial_idx", "gold", "outer_truth"):
            assert [r[key] for r in panel] == [r[key] for r in rows]
        assert all(r["s0_before_after"][0] == 1 for r in panel)
    actual = tuple(sum(r["pred"] == r["gold"] for r in p) for p in (before, after))
    actual += tuple(sum(r["erroneous_pop_valid_s0"] for r in p) for p in (before, after))
    actual += (sum(r["s0_before_after"][1] == 0 for r in after),)
    assert actual == expected, (corpus, actual)
    assert all(r["erroneous_pop_valid_s0"] == r["erroneous_rel_valid_s0"] for r in after)
    print(corpus, "reads before/after, removals before/after, empty after", actual)
assert sum(t["erroneous_pop_valid_s0"] > 0 for t in after) == 13
assert (after[0]["pred"], after[0]["outer_truth"], after[0]["s0_before_after"]) == ("2", "7", [1, 0])

summary = read("qwen05b*summary")
assert summary["suite_id_passed_at_inference"] is False
base = summary["v3_confirm_blind"]
assert base["readout_path_fired_counts"] == dict(direct_vote=747, beta0_hidden_inject=160, pass_through=5)
assert base["peak_host_rss_bytes"] == 1907523584
labels = set()
for suffix, q, e in [("05b*local_w256", 4, 4), ("05b*unified_full_kv", 174, 7),
                     ("7b*full_kv", 95, 40), ("05b*adapted_full_kv_lora", 638, 99),
                     ("05b*eqsup_track_e1", 671, 130), ("05b*merged_lora_full_kv", 696, 153),
                     ("05b*unified_v7", 897, 333)]:
    result = read("blind_score_qwen" + suffix)
    labels.add(result["labels_sha256"])
    assert result["unique_prediction_ids"] == 912
    assert all(result[k + "_prediction_ids"] == 0 for k in ("missing", "extra", "duplicate"))
    suites = result["by_suite"]
    for field, total, expected in (("queries_exact", 912, q), ("episodes_exact", 348, e)):
        counts = [list(map(int, s[field].split("/"))) for s in suites.values()]
        assert [sum(col) for col in zip(*counts)] == [expected, total]
        assert score(result[field], total) == expected
    groups = [score(suites[name]["groups_exact"], n)
              for name, n in zip(("robin", "derived_depth2", "sqlite"), (32, 32, 5))]
    assert groups == ([28, 26, 5] if q == 897 else [0, 0, 0])
    if q in (174, 638, 671, 696):
        assert result["max_live_kv_bytes"] == 224452608
    print(suffix, q, e, groups)
assert len(labels) == 1
assert result["predictions_sha256"] == base["predictions_sha256"]
assert (result["max_live_kv_bytes"], result["max_live_edit_bytes"]) == (3145728, 21620)
assert suites["robin"]["current_or_derived_exact"] == "384/384"
assert suites["robin"]["historical_exact"] == "119/128"
assert suites["derived_depth2"]["by_variant"]["w5_swapped"] == "26/32"
assert all(suites[k]["queries_exact"] == "80/80" for k in ("python", "document", "sqlite"))
source = read("blind_score_real_stdlib*")
assert {k: score(s["episodes_exact"], 92) for k, s in source.items()} == dict(
    nolm_parser_dict=2, local_w256=2, full_kv=1, adapted_full_kv_lora=8, unified_v7_run8=2)
assert all(s["groups_exact"] == "0/28" for s in source.values())

speed = read("cuda_t1_native*")
assert set(speed["mixed_op_restore_freegen_parity"].values()) == {0.0}
for length, expected in [("L512", [285.87, 299.67, 299.92, 226.43]),
                         ("L4096", [284.56, 298.03, 298.56, 83.83])]:
    arms = speed["sizes"]["125m"][length]["arms"]
    assert [arms[name]["decode_tok_per_sec_median"] for name in
            ("HeadSub-81a00c6-ParStream-CG", "DeltaNet-CG", "HeadReduced-CG", "RoPE-CG")] == expected
def conditional_loss(target, encoding):
    return sum(math.log2(encoding.count(m) /
                         sum(y == t and v == m for y, v in zip(target, encoding)))
               for t, m in zip(target, encoding)) / 4


x, y = zip(*product((0, 1), repeat=2))
policies = {m: .75*conditional_loss(x, m) + .25*conditional_loss(y, m)
            for m in product((0, 1), repeat=4)}
assert min(policies.values()) == .25
assert {m for m, cost in policies.items() if cost == .25} == {x, tuple(1-b for b in x)}
print("At p=3/4 only the two encodings of the frequent bit minimize loss.")

restart = read("p2_preswap*")
assert restart["source_receipt"].endswith("cd8439d_p2_headsub_t030_mps_s101.json")
for panel, expected in zip(("seen_L0", "seen_L256", "unseen_L256"),
                           ((16, 6, 16, 16), (16, 5, 16, 16), (15, 4, 15, 14))):
    part = restart["panels"][panel]
    trials = part["trials"]
    assert [t["trial_idx"] for t in trials] == list(range(16))
    successes = {mode: set() for mode in ("full_prefix", "bank_alone", "bank_alone_with_nl")}
    for trial in trials:
        assert trial["intersect_ok"] and trial["v_err"] < .0001
        a, b = trial["va"], trial["vb"]
        answers = {"a+b": str(a+b), "a-b": str(a-b), "b-a": str(b-a)}
        assert {k: v["gold"] for k, v in trial["ops"].items()} == answers
        for mode, ok in successes.items():
            if all(trial["ops"][name][mode + "_pred"] == gold for name, gold in answers.items()):
                ok.add(trial["trial_idx"])
    full, bare, restored = successes.values()
    strict = score(part["bank_alone_with_nl_delimiter"]["full_verified_swap_with_nl"])
    assert (len(full), len(bare), len(restored), strict) == expected
    print(panel, "full, bare, delimiter, strict", expected)
assert len(restored - bare) == 12 and len(bare - restored) == 1 and len(full ^ restored) == 2
assert [trials[0]["ops"]["a+b"][mode + "_pred"] for mode in successes] == ["10", "9", "10"]

def perplexity(blocks):
    return math.exp(sum(blocks) / (128 * len(blocks)))


channels = read("read_channels")
earlier = read("status_read")
feedback = read("studio*ssf*")
plain = read("studio*clean*")
assert feedback["ckpt_sha256"] == channels["checkpoint_sha256"] == earlier["checkpoint_sha256"]
assert channels["token_array_sha256"] == earlier["token_array_sha256"]
assert channels["status_equal"] and channels["binary_flags"]
assert len(channels["returned_tensors_equal"]) == 11
assert channels["status_substitution_changed_positions"] == 499
assert channels["total_targets"] == 3072 and channels["modules"][1] == "heapq"
normal = channels["block_nll_sums"]["normal"]
for method, values in {"normal": (228.576, 228.442), "zero": (228.592, 228.510),
                       "previous": (228.560, 228.488), "read_zero": (232.310, 233.003),
                       "both_zero": (232.341, 233.079)}.items():
    rows = channels["block_nll_sums"][method]
    assert len(rows) == 6 and all(len(m) == 4 for m in rows)
    if method in earlier["block_nll_sums"]:
        assert earlier["block_nll_sums"][method] == rows
    losses = [v for module in rows for v in module]
    result = tuple(round(perplexity(v), 3) for v in (losses, losses[:4] + losses[8:]))
    assert result == values
    wins = sum(a < b for module, edited in zip(normal, rows) for a, b in zip(module, edited))
    if method == "read_zero":
        assert sum(sum(a) < sum(b) for a, b in zip(normal, rows)) == 4
    if method != "normal":
        assert wins == {"zero": 14, "previous": 11, "read_zero": 19, "both_zero": 18}[method]
    print(method, "perplexity, with and without heapq", result, "normal wins", wins)
for model, expected in ((feedback, [0, 0, 0]), (plain, [1, 0, 0])):
    assert model["n0_legit_all6"]["legit_by_op"]["PUSH"] == "0/160"
    probes = [model[k + "_filler_2x2_and_fork"]["S0_open_f96"]
              for k in ("orig_wt103", "fresh_wt103", "python_code")]
    assert all(probe["s0_valid_before_filler"] == "0/16" for probe in probes)
    assert [score(probe["post_filler_fork_both_exact"]) for probe in probes] == expected
assert round(read("stateformer*c72473f*")["runs"][0]["python_stdlib_ppl_wiped"], 2) == 61.19
for version, expected in (("ssf_headsub", (57.43, 0)), ("headsub_t030", (64.02, 14))):
    run, = read("stateformer*p2_cleanhdr_" + version + "*")["runs"]
    assert (round(run["python_stdlib_ppl"], 2), score(run["unseen_lookup"]["L256"]["paired_both_grp"])) == expected
    assert run["overwrite_capacity_curve"]["N512"]["joint_all_variants_exact"] == "0/16"

latest = read("cuda_t1_megafused_v2*")
assert latest["rounds"] == 8 and latest["iters_per_round"] == 40
for length, expected in (("L512", [289.18, 295.13, 296.43, 239.75]),
                         ("L4096", [288.33, 294.80, 295.86, 88.17])):
    arms = latest["sizes"]["125m"][length]["arms"]
    names = ("HeadSub-MegaFusedV2-CG", "DeltaNet-CG", "HeadReduced-CG", "RoPE-CG")
    assert [arms[k]["decode_tok_per_sec_median"] for k in names] == expected
    for k in names:
        times = arms[k]["round_medians_ms"]
        assert len(times) == 8
        assert abs(1000/statistics.median(times) - arms[k]["decode_tok_per_sec_median"]) < .02
    for rival in names[1:3]:
        assert all(t > r for t, r in zip(arms[names[0]]["round_medians_ms"], arms[rival]["round_medians_ms"]))

# Recompute the intervention counts from full-vocabulary predictions.
paired = read("paired")
from stack_controls import audit, CUTS

panel = read("four_histories")
assert panel["inputs"] == paired["inputs"]
metrics = audit(panel)
for cut in CUTS:
    assert metrics["both",cut]["joint"] == 16
    for policy in ("adapted","native"):
        assert metrics[policy,cut]["original"]["histories"] == 0
assert metrics["native","edited"]["original"]["by_read"][0] == [56,64]
assert metrics["adapted","initial"]["original"]["by_read"] == [[64,64]]*3+[[0,0],[64,64]]
initial = panel["results"]["adapted"]["initial"]
extra = read("reuse_control")
assert set(extra) == {"adapted","release","save","both"}
assert all(len(rows)==64 for rows in extra.values())
for i, g in enumerate(panel["cases"]):
    retired = [g["inner"],g["other_inner"]]
    assert initial["original"][i][3] == initial["outer"][i][3] == retired
    assert initial["inner"][i][3][0] == panel["cases"][i^2]["inner"] != g["inner"]
    y = g["edits"][0]
    for policy in extra:
        restored = [g["live"],y] if policy in ("release","both") else retired
        assert extra[policy][i] == [[g["new"],y],restored,[g["outer"],g["other_outer"]]]
primitive = read("stack_primitive")
assert set(primitive) == {"2.0","32.0"}
for kappa, scans in primitive.items():
    assert set(scans) == set(CUTS)
    for scan in scans.values():
        assert (scan["histories"],scan["quartets"]) == (64,16)
        assert (0.3819 < scan["max_error"] < 0.382 if kappa == "2.0" else 0 <= scan["max_error"] < 1e-38)
print("Archived quartet rollback controls verified for 16 quartets, two keys and three cuts")
single = read("branches")
assert paired["inputs"] == single["inputs"] and paired["counter"] == single["rows"]
assert [paired[k] for k in ("vocabulary","parameters","layers","controller_parameters")] == [50257,17746733,6,3072]
assert [paired[k] for k in ("counter_length","counter_zeros","counter_blocks","text_blocks")] == [4320,3240,1,16]
assert paired["test_ids"] == "3fd5668b0c0694d0f87dc186888b8843d042226767a8687c63e43bd3115c8eb2"
rows = paired["text"]
assert [t["index"] for t in rows] == list(range(16))
for t in rows:
    assert t["line_lengths"] == [2,2]
    assert len({t[k] for k in ("live","outer","inner","source_inner","donor_outer")}) == 5


def hits(t, key):
    outer = t["donor_outer"] if key.endswith("_donor") else t["outer"]
    inner = t["source_inner"] if key.endswith("_source") else t["inner"]
    gold = [t["live"],inner,outer,outer]
    assert len(t[key]) == 4
    return [int(a == b) for a,b in zip(t[key],gold)]


for key, expected in (("native",[13,0,0,0,0]),("commands",[13,0,0,0,0]),
                      ("silence",[13,0,0,0,0]),("both",[16]*5),("adapted",[14,16,0,16,0])):
    trials = [hits(t,key) for t in rows]
    counts = [sum(col) for col in zip(*trials)] + [sum(map(all,trials))]
    assert counts == expected
    print(key, counts)
assert sum(all(hits(t,"adapted")) for t in paired["counter"]) == 7
assert all(all(hits(t,"both")) for t in paired["counter"])
assert [sum(all(hits(t,k)) for t in rows) for k in ("both_source","both_donor")] == [16,15]
for key, signature, n in (("both_no_inner",[1,0,1,1],15),("both_no_outer",[1,1,0,0],13)):
    valid = [hits(t,key) for t in rows if all(hits(t,"both"))]
    assert valid.count(signature) == n and valid.count([1]*4) == 16-n

for gap, expected in (("0",[16]*4),("4",[16,0,16,0]),("82",[14,0,16,0]),("400",[14,6,13,2])):
    flags = []
    for t in rows:
        a,b = t["delays"][gap]
        if gap == "0":
            assert a[1:] == b[1:] == [t["outer"],t["inner"]]
        else:
            assert a[1] == a[2] and b[1] == b[2]
        v = [a[0] == b[0] == t["live"],a[1] == t["outer"],b[2] == t["inner"]]
        flags.append(v+[all(v)])
    assert list(map(sum,zip(*flags))) == expected
    print("Gap", gap, expected)

for name, stats in (("v2_zero_bypass",[1526.22,1828.42,42.15,68.88]),
                    ("v3_iso",[1696.30,1858.78,47.97,66.53])):
    d = read("l4_stage1_delta_"+name+"_s101")
    assert d["wt_sha"] == paired["test_ids"][:12] and d["py_sha"] == "ce144ab2b4a6"
    e = d["option_a_eval"]
    assert [round(e[k],2) for k in ("wt103_ppl","wt103_ppl_wiped","python_ppl","python_ppl_wiped")] == stats
    assert e["heldout_rr_L256"]["s0_swap_rb_donor"] == "0/16"

# The same answer intervention is computed both jointly and in disjoint loss blocks.
from statistics import median
signal = read("text_derivatives")
assert signal["q"] == [0,.5,1] and signal["u"] == .5
for k, mids, neg in (("answer",[5.23,.09,-4.22],[0,4,16]),("summed",[-122.52,-61.01,.81],[16,16,6])):
    sets = list(zip(*(x[k] for x in signal["rows"])))
    assert [round(median(v),2) for v in sets] == mids
    assert [sum(a<0 for a in v) for v in sets] == neg
    print(k,mids,neg)
for data, j, ref, expected in ((read("split"),0,read("derivatives"),0),
                               (read("split"),1,signal,6),(read("rotate"),0,signal,6),
                               (read("rotate"),1,None,7)):
    totals, answers, filler, prefix = [], [], [], []
    assert len(data["rows"]) == 16
    for i, t in enumerate(data["rows"]):
        s = t["split"]
        assert t["index"] == i and s["through_rollback"][j] == 0
        total = sum(v[j] for v in s.values())
        ans = s["answer"][j]
        if ref:
            h = ref["rows"][i]
            assert h["index"] == i and h["inner"] == rows[i]["source_inner"]
            assert h["outer"] == rows[i]["outer"] and h["live"] == rows[i]["live"]
            assert abs(ans-h["answer"][2]) < .001 and abs(total-h["summed"][2]) < .001
        if not i:
            assert abs(t["fd_total"][j]-total) < .02 and abs(t["fd_answer"][j]-ans) < .02
        totals.append(total)
        answers.append(ans)
        filler.append(s["second_filler"][j])
        prefix.append(s["query"][j])
    assert max(answers) < 0 and sum(x<0 for x in totals) == expected
    if ref is signal:
        assert [round(median(v),2) for v in (filler,prefix,answers)] == [1.54,2.83,-4.22]
    if data["conditions"][j] == "counter":
        assert round(median(filler),2) == 56.22
    print(data["conditions"][j], "sum opposes release:",sum(x>0 for x in totals))

# Historical scratch/refit archive checks (formerly Figure 2 in extended draft).
panels = ["gap4","gap80","gap400","zero","one","gap400","direct","release","forced"]
targets = read("scratch")["targets"]
assert len(targets)==16 and all(len(set(t))==4 for t in targets)
for row, ending in enumerate(("-text","")):
    for col, model in enumerate(("scratch","refit")):
        data = read(model + ending)
        assert data["targets"] == targets and data["inputs"][1] == paired["inputs"][2]
        assert data["inputs"] == read(model)["inputs"]
        assert (data["filler"]==paired["test_ids"] if ending else
                (data["counts"],data["zeros"])==(4320,3240))
        reports = data["panels"]
        whole = {}
        for key,panel in reports.items():
            assert panel["logical"] == panel["backing"] == (37870912,37862720)[col]
            seq = {"zero":[0], "one":[0,2]}.get(key,[0,1,2] if key.startswith("gap") else [3,0,2])
            assert panel["sequence"] == seq
            answers = panel["answers"]
            assert len(answers)==len(seq) and all(len(a)==16 for a in answers)
            whole[key] = sum(all(a[i]==t[k] for a,k in zip(answers,seq)) for i,t in enumerate(targets))
        for j,key in enumerate(panels):
            assert 0 <= whole[key] <= 16
        new, first, last = reports["release"]["answers"]
        assert all((new[i],last[i])==(t[3],t[2]) for i,t in enumerate(targets))
        if col:
            direct = reports["direct"]["answers"][1]
            assert direct == reports["forced"]["answers"][1]
            stale_ids = {i for i,t in enumerate(targets) if first[i]==t[1]}
            assert len(stale_ids)==(1 if ending else 8)
            assert stale_ids == {i for i in range(16) if first[i]!=direct[i]}
            assert all(direct[i]==targets[i][0] for i in stale_ids)
            assert reports["hold"]["answers"][1] == [t[1] for t in targets]
        else:
            assert first == [t[2] for t in targets]
        print(model+ending, "Figure 2", [whole[k] for k in panels])

# Tables 14 and 15. The same 32 problems are used in each budget.
by_budget = read("reversible")["runs"]
for n, expected, changed, med in [("8",[3,0,3,0],32,.1963),("160",[31,30,31,29],20,.0429)]:
    sample = by_budget[n]
    assert [r["index"] for r in sample] == list(range(32))
    assert all(all(math.isfinite(x) and x >= 0 for x in r.values()) for r in sample)
    passed = [[r[k] < .1 for k in ("A","B","restored")] for r in sample]
    assert list(map(sum,zip(*passed))) + [sum(map(all,passed))] == expected
    assert all(r["drift"] == r["continued"] == 0 and r["restored"] == r["A"] for r in sample)
    assert all(min(r["obsolete_A"],r["obsolete_B"]) >= .1 and r["stale"] > .006 for r in sample)
    assert sum(r["change"]>0 for r in sample)==changed
    assert round(statistics.median(r["stale"] for r in sample),4)==med
    print(n, "examples", expected, "stale projector changed all 32")
# Table 16. The same 256 problems are used in each comparison.
rows = read("continued")["rows"]
assert [r["id"] for r in rows] == list(range(256))
assert all(math.isfinite(x) and x >= 0 for r in rows for x in r.values())
for basis, expected in [("basis0_", [241,245,241,231]), ("basis1_", [3,0,3,0])]:
    flags = [[r[basis+k] < .1 for k in ("a","b","restored")] for r in rows]
    assert list(map(sum,zip(*flags))) + [sum(map(all,flags))] == expected
    assert all(r[basis+"a"] == r[basis+"restored"] for r in rows)
    print(basis, "A, B, restored, joint", expected)
for mode, expected in [("full_", [241,250,241,236]), ("weights_", [0,250,0,0])]:
    assert all(r[mode+k] == 0 for r in rows for k in ("during","after","drift"))
    flags = [[r[mode+k] < .1 for k in ("silent","b","resumed")] for r in rows]
    assert list(map(sum,zip(*flags))) + [sum(b and a for _,b,a in flags)] == expected
    print(mode, "silent, B, resumed, joint", expected)
for r in rows:
    assert r["full_b"] == r["weights_b"]
    assert r["basis0_a"] == r["full_silent"] == r["full_resumed"]
    assert r["full_vs_direct"] == r["full_resumed_vs_direct"] == 0
    assert min(r["weights_vs_direct"],r["weights_resumed_vs_direct"]) > 0
replay = read("continued-replay")
assert replay["features"] != read("continued")["features"]
rows = replay["rows"]
assert [r["id"] for r in rows] == list(range(256))
assert all(math.isfinite(x) and x >= 0 for r in rows for x in r.values())
for r in rows:
    assert r["reference_rollback_delta"] == r["full_vs_direct"] == r["full_resumed_vs_direct"] == 0
    assert r["full_b"] == r["weights_b"]
    assert r["basis0_a"] == r["full_silent"] == r["full_resumed"]
    assert r["weights_silent"] >= .1 and r["weights_resumed"] >= .1
    for label in ("full_", "weights_"):
        assert all(r[label+k] == 0 for k in ("during","after","drift"))
assert sum(r["basis0_a"] < .1 for r in rows) == 244
assert sum(r["full_b"] < .1 for r in rows) == 242
assert sum(r["full_b"] < .1 and r["full_resumed"] < .1 for r in rows) == 232
print("Uninterrupted reference, 256 exact comparisons in each schedule, 244 vs 0 successful fits")

import eighth_lesson
eighth_lesson.check()
scale = read("trained-scale")
panel = scale["ablation"]
assert (panel["nonterm_trials"], panel["nonterm_flen"], panel["intervention_period"]) == (16, 32, 16)
fields = ("step1_live_exact", "branch_rb_s2_exact", "branch_rel_s2_exact",
          "paired_2x2_complete_exact", "branch_rb_s3_exact", "branch_rel_s3_exact")
for arm, expected in {
    "normal": [16]*6, "corrupt_saved_frames_only": [16,0,16,0,16,16],
    "clear_every_16": [0,0,0,0,5,5], "permute_occupied_payloads": [0,0,0,0,5,5]
}.items():
    row = panel["arms"][arm]
    assert row["no_gold_teacher_forcing"] and row["counterfactual_past_x_future_2x2"]
    assert [score(row[k]) for k in fields] == expected
combo = scale["composite"]
for key in ("orig_a_all4", "orig_b_all4", "world_c_all4_exact"):
    assert score(combo[key]) == 0
    assert score(combo["diagnostic_forced_ops_zero_credit"][key]) == 16
assert len(scale["gates"]) == 6 and sum(scale["gates"].values()) == 1
assert scale["gates"]["gate4_c16_c19_rollup"]
assert not scale["gate4"]["included"] and not scale["gate4"]["checks"]
for stage, win in (("training",5), ("intervention",1), ("gates",1)):
    cfg = scale["window_settings"][stage]
    assert cfg["ram_hash_auth_maxpool"] and cfg["ram_hash_ctx_sp"] and cfg["ram_hash_auth_win"] == win
for model, params, ppl, warm, lookup, familiar, unseen in (
    ("rope",17701376,2341,600,2,2,4), ("deltanet",17733728,2164,300,0,1,3),
    ("deltastack",17758640,2276,300,7,4,14)):
    entry = scale["comparators"][model]
    row = entry["training"]
    assert row["params"] == params and round(row["wikitext103_ppl"]) == ppl
    assert row["steps"] == 2700 and row["steelman_stage1_l0_warmstart_steps"] == warm
    assert score(entry["read"]["exact"], 8) == lookup
    for split, expected in (("familiar", familiar), ("held_out", unseen)):
        assert entry["delayed"][split]["filler_len"] == 400
        assert score(entry["delayed"][split]["exact"]) == expected
assert score(scale["familiar_delay"]["exact"]) == 0
for row in [scale, *scale["comparators"].values()]:
    gap = row["logit_change"]
    assert gap["actual_distance"] == 3084
    delta = gap["target_logit_gap_7_minus_2_A"] - gap["target_logit_gap_7_minus_2_B"]
    assert abs(delta - gap["causal_flip_delta"]) < 2e-6
timing = scale["timing"]
assert (timing["git_sha"], timing["window"], timing["B"], timing["length"]) == ("6823712",128,4,16384)
full, window, augmented = [a["ms_per_step_median"] for a in timing["arms"]]
assert (full, window, augmented) == (10.7084, 1.7788, 1.8582)
assert [round(a["peak_vram_mb"]) for a in timing["arms"]] == [2553,275,296]
assert round(100*(augmented/window-1),2) == 4.46
assert round(full/augmented,4) == 5.7628
controls = read("source-and-cost")
for metric, expected in (("depth4_nested_4x_push_4x_rb_all5_exact",47),
                         ("depth4_mixed_4x_push_2x_rel_2x_rb_all3_exact",43)):
    assert sum(score(c["depth"][metric]) for c in controls["controllers"].values()) == expected
assert sum(score(c["placement"],4) for c in controls["controllers"].values()) == 1
assert sorted(controls["closed_pool"].values()) == [[7,30]]*2 + [[9,30]]*2
assert sorted(x["elapsed_s"] for x in controls["comparison"].values() if "elapsed_s" in x) == [38.39,161.47]
print("Figure 1, all intervention arms, supplied operations, audit exclusions and Table 19 checked")
train = scale["training"]
assert train["ckpt_filename"] == scale["ckpt_file"]
assert train["seed"] == scale["seed_provenance"]["ckpt_meta_seed"] == 101
assert (train["params"],train["steps"],train["scored_tokens_total"]) == (123859015,3000,10173590)
assert (train["python_stdlib_ppl"],train["wikitext103_ppl"]) == (44.4505,1819.2695)
assert train["short_group"] == "16/16" and train["held_out_value_swap"] == "0/16"
assert train["unseen_lookup"] == {"L0":"16/16","L256":"16/16","L1024":"11/16","L4096":"5/16"}
stream = train["stream"]
assert stream["stream_long_len"]==65536 and stream["vram_measured_on_cuda"]
assert round(stream["peak_vram_L65k_mb"]/stream["peak_vram_256_mb"],4)==1.0086
assert stream["unseen_savepoint_rollback_exact"]=="4/4"
assert stream["unseen_savepoint_release_exact"]==stream["unseen_savepoint_paired_exact"]=="0/4"
small = scale["earlier_series_followup"]
for corpus, percent in (("python_stdlib",43.3), ("wikitext103",16.4)):
    assert round(100*(train[corpus+"_ppl_wiped"]/train[corpus+"_ppl"]-1),1) == percent
assert (round(small["wikitext103_ppl"],1), round(small["python_stdlib_ppl"],1)) == (1802.0,48.8)
assert small["seen_lookup"]["L0"]["paired_both_grp"] == small["seen_lookup"]["L256"]["paired_both_grp"] == "16/16"
assert small["wiped_seen_lookup_maxL"]["paired_both_grp"] == "0/16" and small["reuse"] == "0/4"
assert small["lookup"]["512"]["exact"] == small["lookup"]["4096"]["exact"] == "8/8"
assert small["authority"] == "5/8" and sum(small["gates"].values()) == 4 and len(small["gates"]) == 5
assert set(small["swap_details"].values()) == {"16/16"}
assert [score(small["nonterminal_chains"][k]) for k in ("step1_live_exact","branch_rb_s2_exact","branch_rel_s2_exact","history_a_paired_exact","paired_2x2_complete_exact")] == [16,16,12,13,12]
assert (small["revision"],small["params"],small["steps"],small["seed"])==("930c6f8",17919559,3000,303)
assert small["unseen_lookup"]=={"L0":"16/16","L256":"16/16"}
assert small["arithmetic"]==small["swap"]=="0/16" and small["release400"]=="12/16"
assert small["placement"]=="0/4" and small["short"]=="12/16"
assert len(small["depth"]["cases"])==16
assert all(int(c["pred_normal"])==c["expected_val"] and c["max_depth_reached"]==4 for c in small["depth"]["cases"])
assert scale["window"] == 128 and scale["git_sha"] == "f7d0872"
for length, expected in zip(("512","4096","16384"),("0/8","7/8","8/8")):
    x = scale["lookup"][length]
    assert x["exact"] == "8/8" and x["savepoint_rb_exact"] == expected
held = scale["held_out"]
for i in ("1","2"):
    assert held["normal"]["rb_q"+i] == held["swap_S0_only"]["rb_q"+i+"_donor"] == "16/16"
    assert held["disable_stack"]["rb_q"+i] == "0/16"
assert held["noecho_rb_400"]["exact"] == "0/16"
assert [scale["paired_release"][g]["paired_4of4_exact"] for g in ("0","6","400")] == ["16/16","0/16","1/16"]
assert scale["paired_release"]["400"]["rb_rel"] == "1/16"
assert all(scale[k]["actual_distractor_edits"] == 512 for k in ("reuse","placement","four_histories"))
assert scale["placement"]["pairs_exact"] == scale["four_histories"]["histories_4of4_exact"] == "0/4"
assert scale["reuse"]["auth_4of4_exact"] == "1/4"
cases = scale["cycle19_autonomous_d4_extrapolation"]["cases"]
assert len(cases)==16 and max(r["max_depth_reached"] for r in cases)==1
assert sum(int(r["pred_normal"]) == r["expected_val"] for r in cases)==2
assert scale["double_rollback"]["continuation_exact_match"] == "0/4"
print("125M training summary and evaluation panels checked, including all 16 depth traces")
# Section 14, separate L4 experiments. The filenames do not set the window.
train, decode = read("train-l4"), read("decode-l4")
assert train["config"]["win"] == 128 and decode["config"]["win"] == 512
assert all(d["all_finite"] and d["gpu_name"] == "NVIDIA L4" and d["bf16"] for d in (train, decode))
means = [statistics.mean(train[k]["round_ms"]) for k in ("A_FullRoPE","B_SWA512")]
for suffix in ("","_par"):
    arm = train["variants"]["hash_kolmo4t_swa512"+suffix]
    assert arm["d_key"] == 64 and len(arm["arm_round_ms"]) == 5
    means.append(statistics.mean(arm["arm_round_ms"]))
assert [round(x,2) for x in means] == [724.48,655.77,805.80,904.95]
assert [round(x/means[0],3) for x in means[2:]] == [1.112,1.249]
ratios = {}
for point in decode["points"]:
    candidate = point["C_SWA512_HashKolmo"]
    assert candidate["parity_err_isolated"] == 0
    controls = [point["A_FullRoPE_"+k] for k in ("compile","cudagraph","eager")]
    assert all(len(arm["repeat_ms"]) == 4 for arm in [candidate]+controls)
    fastest = min(statistics.median(arm["repeat_ms"]) for arm in controls)
    elapsed = statistics.median(candidate["repeat_ms"])
    ratios[point["B"],point["ctx_len"]] = round(fastest/elapsed,3)
assert ratios == {(1,512):.782,(1,4096):1.015,(1,8192):1.226,(1,16384):1.704,
                  (4,4096):1.495,(4,8192):2.391,(4,16384):4.225}
print("L4 training ms", means, "decode ratios", ratios)
assert round(means[2]-1.05*means[0],2) == 45.10
assert round(100*(means[2]-1.05*means[0])/(means[2]-means[1]),1) == 30.1
ownership = read("ownership")
assert ownership["device"] == "cpu"
coverage = set()
for row in ownership["rows"]:
    same = row["buckets"][0] == row["buckets"][1]
    cosine = row["cosine"]
    kind = "separate" if not same else "orthogonal" if abs(cosine) < 1e-5 else "aligned"
    group = row["source"],row["width"],kind
    coverage.add(group)
    if group == ("profile",64,"aligned"):
        assert cosine == 3/16
    control, undone, weak0, weak, released = (row[k] for k in
        ("without_write","rollback","weak_control","weak_rollback","release"))
    assert undone["payload_after_suffix"] == 7 and undone["tag_is_a"] == (not same)
    assert control["tagged"] == weak0["tagged"] == [7,0,0]
    assert undone["tagged"][:2] == ([0,7] if same else [7,0])
    assert weak["tagged"] == ([0,7,7.78125] if same else [7,0,1])
    assert weak["matrix"] == weak0["matrix"] and undone["matrix"] == control["matrix"]
    assert abs(undone["matrix"][0]-7) < 2e-6
    assert abs(undone["matrix"][1]-(7*cosine if same else 0)) < 2e-6
    assert control["joint"] == undone["joint"] == weak0["joint"] == weak["joint"] == [7,0,0]
    assert released["joint"] == released["tagged"] == ([0,2,2] if same else [7,2,2])
assert len(ownership["rows"]) == 12
assert coverage == set(product(("profile","trainer"),(32,64),("separate","orthogonal","aligned")))
print("Table 1, 12 selected pairs, separate and joint tags, linear matrix, release and weak writes")
held = read("heldout-rollback")
assert "wikitext-103-raw-v1:test" in held["filler_source"]
reads = held["cycle11_repeated_read"]
assert reads["n_groups"] == 8
for field in ("q1_rb_exact","q2_rb_post_W_exact","q3_rb_post_2W_exact"):
    assert score(reads["native"][field]) == 16
    assert score(reads["disable_stack_sp_hold"][field]) == 0
assert score(reads["native"]["noecho_rb_post_400_exact"]) == 0
assert score(reads["native"]["noecho_rel_post_400_exact"]) == 16
assert score(reads["native"]["paired_persistent_all7_exact"],8) == 0
for gap in ("gap_4","gap_80","gap_400"):
    fork = held["cycle12_invisible_release"]["gaps"][gap]
    assert [score(fork[k]) for k in ("live_after_release","live_after_neutral",
        "rb_after_release_outer7","rb_after_neutral_inner4","all4_paired_exact")] == [16,16,0,0,0]
for arm in ("released_slot_reuse_5_2_7","direct_no_retired_twin_5_2_7"):
    reuse = held["cycle13_released_slot_reuse"][arm]
    assert [score(reuse[k]) for k in ("fresh_write_exact","first_rb_live_exact",
        "second_rb_outer_exact","all3_exact")] == [16,0,0,0]
print("Held-out repeated reads 16/16, delayed rollback 0/16, all seven tests 0/8")

boundary = (root / "command-boundary.txt").read_text().splitlines()
conditions = [
    ("native", 0), ("forced", 16), ("native with forced tx", 16),
    ("forced with native tx", 0), ("native", 16), ("hold#", 0),
    ("holdvar", 16), ("extraNL", 0), ("combined", 16),
    ("only # then gap400", 16), ("auth", 16), ("quote", 16), ("quoted newline", 16),
]
outputs = [line.split(" saved/live ") for line in boundary if " saved/live " in line]
assert len(outputs) == len(conditions)
answers = {}
for (label, record), (expected_label, n_saved) in zip(outputs, conditions):
    saved, live, tokens = record.split(" ", 2)
    assert label == expected_label and (int(saved), int(live)) == (n_saved, 16 - n_saved)
    values = ast.literal_eval(tokens)
    assert len(values) == 16 and values == answers.setdefault(n_saved, values)
assert all(a != b for a, b in zip(answers[0], answers[16]))
combined, = [line for line in boundary if line.startswith("combined inputs ")]
tokens, means = combined.removeprefix("combined inputs ").split(" rb_mean ")
assert ast.literal_eval(tokens)[:4] == ["roll", "back", "\n", "#"]
rates = ast.literal_eval(means.split(" rb_min ")[0])
assert max(rates[:3]) < 0.00003 and round(rates[3], 5) == 0.99435
later = read("command-boundary-followup")
assert later["seed"] == 101 and later["llg_commit"] == "2062873"
effects = later["cycle15_immediate_effect_forced_hold"]
assert [score(effects[k]) for k in ("rb_immediate_effect_post400_forced_hold",
    "rel_then_rb_immediate_effect_gap400_forced_hold", "quote_rollback_hash_stayed_live",
    "quote_nl_rollback_hash_stayed_live")] == [8, 2, 2, 3]
slots = later["cycle13_released_slot_reuse_5_2_7"]
assert score(slots["released_slot_reuse_5_2_7"]["fresh_write_exact"]) == 16
assert score(slots["released_slot_reuse_5_2_7"]["all3_exact"]) == 1
assert score(slots["direct_no_retired_twin_5_2_7"]["all3_exact"]) == 4
print("Table 12b and controls: 13 conditions x 16 predictions, follow-up counts checked")
for record, expected in [
    ("steps-delayed", {"unprotected_no_rb": (58953,[76,144,194,256]),
        "skip_gate_1tick": (58953,[76,96,101,113]), "transactional": (58953,[36,144,194,256])}),
    ("steps-variables", {"rnn_d96": (94791,[39,39,35,35]),
        "flat_bank_no_rb": (13961,[152,159,165,187]), "transactional_bank": (13961,[155,181,202,255])})]:
    arms = read(record)["arms"]
    assert {arm["mode"] for arm in arms.values()} == set(expected)
    for arm in arms.values():
        nparams, counts = expected[arm["mode"]]
        assert arm["n_params"] == nparams and arm["frozen_identical_sha"]
        for t,n in zip(("1","2","4","8"),counts):
            rate = arm["acc_by_ticks"][t]["all_256_acc"]
            assert [i for i in range(257) if abs(i/256-rate) <= .000050001] == [n]
    print(record, "12 counts recovered from rounded rates")
ratios = []
for buckets, width in ((32,32),(32,64),(64,32)):
    d = read(f"matrix-train-{buckets}-{width}")
    cfg = d["config"]
    assert d["git_sha"] == "32bd66f" and d["gpu_name"] == "NVIDIA L4" and d["bf16"]
    assert [cfg[k] for k in ("b","sl","win","hash_n_buckets","hash_d_key")] == [4,4096,128,buckets,width]
    assert d["interleaved"] and d["all_finite"]
    variants = list(d["variants"].values())
    assert len(variants)==2 and {v["parallel_stream"] for v in variants} == {True,False}
    for v in variants:
        assert v["hash_matrix_delta"] and v["win_actual"] == 128 and v["all_block_fallback_count"] == 0
        a,b = v["arm_round_ms"],v["rope_round_ms"]
        assert len(a)==len(b)==5 and b == d["A_FullRoPE"]["round_ms"]
        assert all(math.isfinite(x) and x>0 for x in a+b)
        ratios.append(statistics.mean(a)/statistics.mean(b))
assert [round(x,3) for x in (min(ratios),max(ratios))] == [1.125,1.147]
print("L4 matrix training, six ratios from five rounds each",ratios)
import editing
editing.check(read)
import continuations
continuations.check(read)
import twospeed_check
twospeed_check.check(read)
print("Evidence checks passed. No training or inference was run.")
