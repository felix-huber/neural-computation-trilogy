"""Lean 4.37.1. Full mode checks the 960-profile certificate too."""
from pathlib import Path
import json,sys,subprocess
assert __debug__
def lean(text,expect=None):
    cmd=['lean','+v4.37.1','--stdin']
    p=subprocess.run(cmd,input=text,capture_output=True,text=True)
    evidence=p.stdout+p.stderr
    if expect is not None:
        assert p.returncode==1 and expect in evidence,evidence
        print('Rejected planted false statement',expect)
    else:
        print(evidence.strip(),flush=True)
        assert p.returncode==0 and 'warning:' not in evidence and 'sorryAx' not in evidence
def load(name):return Path(name+'.lean').read_text()
for f in ('Witness','Teaching','Transfer','Placement','source/Probe'):
    lean(load(f))
theory=load('Fast')
if '--quick' in sys.argv:
    theory=theory.split('theorem final_ok')[0]+'end Recovery\n'
    print('Quick mode omits final_ok. Run without --quick for the full check.')
lean(theory+load('Limits'))
lean(load('Witness').replace('[12,12,9,26,24,3,0]','[13,12,9,26,24,3,0]'),'decide')
lean(load('Teaching').replace('pass [0,6] = [5,50,55]', 'pass [0,1] = [5,50,55]'),'decide')
lean(load('Placement').replace('[(5,1)]','[(5,2)]'),'native_decide')
audit=json.loads(subprocess.check_output([sys.executable,'-B','enumerate_designs.py']))
assert audit==json.loads(Path('audit_design.json').read_text())
print('Design enumeration reproduced')
if '--live' in sys.argv:
    subprocess.run([sys.executable,'-B','verify.py','--live','--lean'],cwd='source',check=True)
