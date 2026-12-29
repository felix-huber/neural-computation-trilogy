"""Rebuild the paired rollback and edit comparisons from saved CPU outputs."""
from itertools import product
import math


def check(read):
    def data(name):
        d = read("editing/" + name)
        assert d["checkpoint"].startswith("94d91aa41c3a8265")
        assert d["layer"].startswith("094d023") and d["buckets"] == 32
        return d

    def rows(name):
        return data(name)["rows"]

    trials = rows("secrets")
    for mode, counts in [("native", (32,25,0)), ("full", (32,16,32)),
                         ("reduced", (32,16,26)), ("disabled", (0,32,0))]:
        a, c = [[x for x in trials if x["mode"] == mode and x["kind"] == h]
                for h in ("abort", "commit")]
        for group in (a, c):
            assert len(group) == 32
            assert {(x["i"], x["secret"]) for x in group} == set(product(range(16,32), (1,7)))
        assert all(x["correct"] for x in c)
        assert (sum(x["correct"] for x in a), sum(x["guess"] == x["secret"] for x in a),
                sum(x["same"] for x in a)) == counts
        assert sum(x["same_update"] for x in a) == counts[2]
    pair = [x for x in rows("distinguish") if x["mode"] == "reduced"]
    assert len(pair) == 16 and all(x["all_state_equal"] and not x["vs_clean"] for x in pair)
    undo = rows("undo")
    assert len(undo) == 32 and all(all(x[k] for k in ("clean","abort","commit","state","logits","learning")) for x in undo)
    streaming = rows("combined")
    assert len(streaming) == 16 and sum(x["raw"]["flips"] for x in streaming) == 1
    assert all(not x["raw"]["bits"] and x["pending"]["bits"] for x in streaming)

    stress = rows("stress")
    histories = [("clean",0),("abort",2),("abort",4),("commit",2),("commit",4)]
    index = {(x["i"],x["kind"],x["secret"]): x for x in stress}
    assert len(index) == len(stress) == 80
    assert set(index) == {(i,h,s) for i in range(16,32) for h,s in histories}
    for h, n in zip(("clean","abort","commit"), (14,28,28)):
        assert sum(x["answer"] for x in stress if x["kind"] == h) == n
    for i in range(16,32):
        for s in (2,4):
            x = index[i,"abort",s]
            assert x["state"] and x["logits"] and x["update"]
            assert x["answer"] == index[i,"clean",0]["answer"]
    keys = [28,29,30]
    assert sorted({x["i"] for x in stress if not x["answer"]}) == keys
    marks = [0,1,2,8,32,128,512]
    results = {}
    displacement = []
    for i in keys:
        d = data(f"case-{i}")
        assert len(set(d["targets"])) == len(d["targets"]) == 512
        assert d["targets"][0] == index[i,"clean",0]["d"]
        for run in d["results"]:
            assert abs(run["cos"] - index[i,"clean",0]["cos"]) < 1e-6
            for x in run["rows"]:
                h, s, m, t, n = [x[k] for k in ("history","secret","mode","scenario","n")]
                tag = (i,h,s,m,t,n)
                assert tag not in results and x["i"] == i
                results[tag] = x
                assert x["a"][0] == (s if h == "commit" else 5)
                for k in ("a","b","d","early"):
                    if k in x:
                        target, ok, prediction, margin = x[k]
                        assert ok == (prediction == " " + str(target)) and math.isfinite(margin)
                assert x["b"][:2] == [7,True]
                if n and t != "restore_vector":
                    assert x["d"][:2] == [1+((511 if t=="one" else n-1)+i)%7,True]
                if t == "distinct" and n:
                    assert x["early"][0] == 1+i%7
                if m == "C":
                    assert max(map(abs,x["dq"])) < 1e-5
                if m == "A" and t == "cycle" and n == 512:
                    assert x["a"][1] == index[i,h,s]["answer"]
                    residual = [u-run["cos"]*v for u,v in zip(x["dq"],x["dk"])]
                    if h == "clean":
                        displacement.append(round(math.hypot(*residual),3))
    assert displacement == [0,1.596,2.117]
    def group(m,t,n):
        return [results[i,h,s,m,t,n] for i in keys for h,s in histories]

    def count(m,t,n,key="a"):
        return sum(x[key][1] for x in group(m,t,n))

    for t, expected in [("cycle",[15,15,12,6,15,8,5]), ("distinct",[15,15,14,6,8,2,1])]:
        assert [count("A",t,n) for n in marks] == expected
        for m,n in product("ABCDE",marks):
            group(m,t,n)
    for m, target in zip("ABCDE", [(5,1,0),(15,15,0),(15,15,0),(15,15,15),(15,1,15)]):
        assert (count(m,"cycle",512),count(m,"distinct",512),count(m,"distinct",512,"early")) == target
    assert count("A","one",1) == 15
    gap = max(abs(a-b) for x,y in zip(group("A","one",1),group("A","cycle",512))
              for a,b in zip(x["dk"],y["dk"]))
    assert round(gap,3) == 1.027
    raw, filtered = [[x for x in rows("directions") if x["mask"] == mode]
                     for mode in ("all","target_only")]
    assert len(raw) == len(filtered) == 15
    for i, events, drift, n in zip(keys, [0,73,73], [0,.579,.743], [3,5,2]):
        g = [x for x in raw if x["i"] == i]
        assert len(g) == 5 and all(x["other"] == events and x["restored"]["a"][1] for x in g)
        assert round(max(x["q_restore"] for x in g),3) == drift
        assert sum(x["obs"][-1]["a"][1] for x in filtered if x["i"] == i) == n
    for x in filtered:
        assert [o["n"] for o in x["obs"]] == marks and x["obs"][-1]["d"][1]
        assert max(o["residual"] for o in x["obs"]) < 9e-7
        assert x["one_vector_error"] < 6e-7 and x["q_restore"] < 1e-6
    for name, modes in [("paired","ABCDE"),("prefix_identity","D")]:
        trials = rows(name)
        assert len(trials) == 12*len(modes)
        assert {(x["i"],x["mode"],x["scenario"],x["secret"]) for x in trials} == set(
            product(keys,modes,("cycle","distinct"),(2,4)))
        for x in trials:
            match = name == "prefix_identity" or x["mode"] != "D"
            assert all(x[k] == match for k in ("state","logits","update"))
    # Recompute every position bin from predictions, independently of saved totals.
    all_reads = rows("all_reads")
    assert len(all_reads) == 9
    for m, bins, saved in [("A",[22,32,24,19,26,35,43,115],0),
                           ("C",[23,33,24,19,29,31,41,112],3),
                           ("D",[192]*8,3)]:
        g = [x for x in all_reads if x["mode"] == m]
        assert sorted(x["i"] for x in g) == keys
        assert sum(x["protected"] == "5" for x in g) == saved
        actual = [0]*8
        for x in g:
            assert x["independent"] == "7" and x["unchanged"]
            assert len(x["predictions"]) == 512
            correct = [v == str(1+(j+x["i"])%7) for j,v in enumerate(x["predictions"])]
            assert sum(correct) == x["correct"]
            for j, ok in enumerate(correct):
                actual[j//64] += ok
        assert actual == bins
    assignments = rows("assignment")
    for mode, failed in [("all", {"buffer","pocket"}), ("assignments", {"buffer","pocket","tower"})]:
        g = [x for x in assignments if x["mask"] == mode]
        assert sorted(x["i"] for x in g) == list(range(16,32))
        assert {x["key"] for x in g if not x["a"][1]} == failed
        assert all(x["d"][1] and x["b"][1] for x in g)
        if mode == "assignments":
            assert all(x["positive"] == 512 for x in g)
    priority = rows("importance")
    assert len(priority) == 24
    for setting, expected in [((0,0,0),3),((1,0,0),0),((.01,0,0),3),((.0001,0,0),3),
                              ((.01,.01,0),3),((.01,1,0),0),((.01,0,64),2),((.01,0,-1),0)]:
        g = [x for x in priority if (x["lam"],x["g"],x["late"]) == setting]
        assert sorted(x["i"] for x in g) == keys
        assert sum(x["a"] == "5" for x in g) == expected
        assert all(x["last"] == x["expected"] and x["b"] == "7" for x in g)
        if setting == (.01,0,0):
            assert round(max(x["drift"] for x in g),3) == .168
    print("24 supplied priority cases verified.")
    print("All 4,608 competitor predictions and 32 write-gate controls checked.")
    print("Paired rollback, independent edits and write-direction controls verified.")
