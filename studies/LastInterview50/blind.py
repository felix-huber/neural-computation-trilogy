import sys,json,shutil,tempfile,subprocess
from pathlib import Path
from successor import read
from compile import save
assert __debug__
def case(i):
    row=json.loads(Path('raw',f'{i}.json').read_bytes())
    all_rows=[]
    wrong=[]
    book=row['training_truth']
    for p,r in zip(row['eval_packets'][:256],row['native_outputs'][512:768],strict=True):
        truth=dict(divmod(book[x],10) for x in p)
        all_rows.append((p[7:],r))
        if any(truth[k]!=v for k,v in enumerate(r)):
            wrong.append((p[7:],r))
    return wrong,all_rows
ids=sorted(int(p.stem) for p in Path("raw").glob("*.json"))
datasets=[c for i in ids for c in case(i)]
with tempfile.TemporaryDirectory() as d:
    shutil.copyfile("extract.py",Path(d)/"extract.py")
    p=subprocess.run([sys.executable,"-I","-B","extract.py"],input=json.dumps(datasets),cwd=d,
                     check=True,stdout=subprocess.PIPE,text=True,timeout=60)
    mappings=json.loads(p.stdout)
assert len(mappings)==100
for j,i in enumerate(ids):
    path=Path(f"records/{i}.bin")
    book,laws=read(path.read_bytes())
    assert mappings[j*2]==mappings[j*2+1]==book
    assert path.read_bytes()==save(mappings[j*2],laws)
print("Standalone extraction with no keys, reference, scores or model. Both first-half conditions matched all 50 records.")
print("Failed only",sum(map(len,datasets[::2])),"all rows",sum(map(len,datasets[1::2])))
