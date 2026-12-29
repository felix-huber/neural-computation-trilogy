import json,shutil,sys,tempfile,subprocess
from pathlib import Path
assert __debug__
root=Path(__file__).resolve().parent
def run(where,file,*args):
    res=subprocess.run([sys.executable,'-B',file,*args],cwd=where,check=True,timeout=240,
                       stdout=subprocess.PIPE,text=True)
    print(file,res.stdout.splitlines()[0],flush=True)

def comparable(path):
    def stable(d):
        return {k:v for k,v in d.items() if k not in ('timings','seconds','archived_assignment') and not k.endswith('_seconds')}
    return json.loads(path.read_bytes(),object_hook=stable)

with tempfile.TemporaryDirectory() as temp:
    scratch=Path(temp)
    for name in ['net','interview','compile','extract','blind','successor','isolate','verify','audit']:
        shutil.copyfile(root/f'{name}.py',scratch/f'{name}.py')
    run(scratch,'interview.py',str(root))
    for name in ['compile','blind','verify','audit']:
        run(scratch,name+'.py')
    for folder in ('raw','records'):
        names=sorted(p.name for p in (scratch/folder).iterdir())
        assert len(names)==50 and names==sorted(p.name for p in (root/folder).iterdir() if not p.name.startswith('.'))
        for name in names:
            a,b=root/folder/name,scratch/folder/name
            if folder=='raw':
                assert comparable(a)==comparable(b),a
            else:
                assert a.read_bytes()==b.read_bytes(),a
    for name in ['audit','compilation','isolated']:
        assert comparable(root/f'{name}.json')==comparable(scratch/f'{name}.json'),name
    print("All 50 predictions and counterfactual panels matched. All 50 records identical. Wall times excluded.")
