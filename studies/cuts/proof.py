from pathlib import Path
import shutil, subprocess
assert __debug__
lean=shutil.which("lean") or str(Path.home()/".elan/bin/lean")
s=Path("Stop.lean").read_text()
assert 'sorry' not in s and 'admit' not in s
log=[]
for old,new in [('e a + r ≤ t','e a + r ≤ t+1'),('4*t+3 ≤ a','4*t+4 ≤ a'),('4 ≤ h8','3 ≤ h8'),('','')]:
    if old: assert s.count(old)==1
    r=subprocess.run([lean,'--stdin'],input=s.replace(old,new),capture_output=True,text=True)
    text=r.stdout+r.stderr
    if old: assert r.returncode==1 and 'omega' in text and 'error' in text,text
    else: assert r.returncode==0 and text.count('depends on axioms')==3,text
    log.append([old,new,r.returncode,text])
    print(old,new,r.returncode,text[:120])
import json
Path('proof.json').write_text(json.dumps(log,indent=2))

