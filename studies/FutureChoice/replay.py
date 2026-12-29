from pathlib import Path
import tempfile, json, shutil, sys, subprocess
root=Path(__file__).resolve().parent
assert __debug__
with tempfile.TemporaryDirectory(prefix="choice-replay-") as work:
    p=Path(work)
    for f in [*root.glob("*.py"),*root.glob("C*.pt"),root/"FutureChoice.lean"]:
        shutil.copyfile(f,p/f.name)
    stages=["order","algebra","edits","horizon","erasure","reset"]
    if "--lean" in sys.argv:stages.append("proof")
    for step in stages:
        result=subprocess.run([sys.executable,"-B",str(p/(step+".py"))],
            cwd=None if step=="proof" else work,capture_output=True,text=True,timeout=160)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        current=json.loads((p/(step+".json")).read_text())
        previous=json.loads((root/(step+".json")).read_text())
        assert current==previous,(step,"receipt mismatch")
        if step=="edits":
            rows=[r for s in current["runs"] for r in s["results"] if r["deleted"]>1]
            assert len(rows)==55 and sum(r["cases"] for r in rows)==20415
            assert all(not r["compiled_wrong"] for r in rows)
            for k,v in current["held_combinations"].items():
                assert (max if k.endswith("max") else sum)(r[k] for r in rows)==v
        if step=="erasure":
            assert len(current)==5
            for r in current:
                assert r["unequal_words_by_length"][-1]==[r["n"],0] and r["differing_queries"]>0
                assert r["matched_bits_per_world"]==65536*(r["n"]+2)
        if step=="reset":
            assert len(current)==5 and all(r["post_reset_classes"]==70 and
              r["bits_by_q"]==list(range(192,-1,-32)) and r["chain_recovered"]==4 for r in current)
        print("MATCH",step,flush=True)

