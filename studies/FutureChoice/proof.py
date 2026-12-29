"""Run using lake env python3 proof.py within a Lean 4.37.1 Mathlib environment."""
from pathlib import Path
import subprocess as sp,re,json
root=Path(__file__).resolve().parent
s=(root/"FutureChoice.lean").read_text()
assert __debug__
names=re.findall(r"^theorem (\w+)",s,re.M)
assert names=="transport shield blind menuBound lateChoice split affineStep".split()
assert not re.search(r"\b(sorry|axiom|admit|unsafe)\b",s)
def run(t):
    return sp.run(["lean","-j1","--stdin"],text=True,input=t,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=140)
r=run(s+"\n"+"\n".join("#print axioms FutureChoice."+n for n in names))
assert r.returncode==0 and "warning:" not in r.stdout and "sorryAx" not in r.stdout,r.stdout
plants=["(∀ x y : Bool, false = false → x = y)",
        "(64^32 : Nat) ≤ 2^191",
        "(64^32 : Nat) ≤ 2^95 * (2^3)^32",
        "(3 : Int) + (1-3) + (1-3) = 0"]
# A one-coordinate toy after two writes s <- 2s+1 from 0. Terminal 3,
# each single omission gives 1. Adding both effects predicts -1 rather than 0.
controls=[]
for p in plants:
    bad=run("import Std\nexample : "+p+" := by decide\n")
    assert bad.returncode==1 and "is false" in bad.stdout and "decide" in bad.stdout,bad.stdout
    controls.append(bad.stdout)
(root/"proof.json").write_text(json.dumps(dict(theorems=names,axioms=r.stdout,controls=controls,
      lean=sp.check_output(["lean","--version"],text=True).strip()),indent=2)+"\n")
print(names,len(controls))

