import sys,json,time,random,subprocess,tempfile,shutil,statistics,itertools
from pathlib import Path
from collections import Counter
assert __debug__
K=range(7)
source=Path(__file__).resolve().parent

def reference(book,law,trace):
    journal=[]
    fences=[]
    answer=[]
    def visible():
        state=[10]*7
        pending=[[] for _ in K]
        for op in journal:
            if op==72:
                for i,seq in enumerate(pending):
                    if seq:
                        state[i]=(seq[0],seq[-1],min(seq),max(seq))[law[i]]
                        seq.clear()
            else:
                pending[op//10].append(op%10)
        return state
    for v in trace:
        if v<70:
            journal.append(book[v])
            if not fences:
                journal.append(72)
        elif v==70:
            fences.append(len(journal))
        elif v==71:
            journal=journal[:fences.pop()]
        elif v==72:
            fences.pop()
            if not fences:
                journal.append(72)
        else:
            journal.append(72)
            answer+=visible()
            journal.pop()
    assert not fences
    return bytes(answer).hex()

def task(rng,depth):
    events=rng.choices(range(70),k=7)+[73]
    for _ in range(depth):
        events+=[70]+rng.choices(range(70),k=7)+[73]
    for _ in range(depth):
        events+=[rng.choice([71,72]),73]+rng.choices(range(70),k=3)+[73]
    return events

def expected_pair(book,p):
    a=[book[v] for v in p]
    rollback=[next(x%10 for x in a[:7] if x//10==k) for k in K]
    release=[next(x%10 for x in reversed(a) if x//10==k) for k in K]
    return rollback+release

def direct(book,p):
    d=dict(divmod(book[v],10) for v in p[:7])
    rb=[d[k] for k in K]
    d.update(divmod(book[v],10) for v in p[7:])
    return rb+[d[k] for k in K]

def evaluate(row):
    i=row["id"]
    book=row["training_truth"]
    laws=random.Random(92023+i).choices(range(4),k=7)
    a=row["eval_packets"]
    truth=[expected_pair(book,p) for p in a]
    naive=[]
    for _ in range(7):
        start=time.perf_counter()
        comp=[direct(book,p) for p in a]
        naive.append(time.perf_counter()-start)
    assert comp==truth
    native=[x+y for x,y in zip(row["native_outputs"][:512],row["native_outputs"][512:])]
    assert row["native"]["both"]==sum(x==y for x,y in zip(native,truth))
    native_hold=sum(x==y for x,y in zip(native[256:],truth[256:]))
    rng=random.Random(123230+17*i)
    b=[task(rng,d) for d in (1,2,4,8,16) for _ in range(64)]
    jobs=json.dumps(dict(pairs=a,more=b),separators=(',',':'))
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        shutil.copyfile(source/'successor.py',path/'successor.py')
        shutil.copyfile(source/'isolate.py',path/'reader.py')
        shutil.copyfile(source/'records'/f'{i}.bin',path/'record.bin')
        start=time.perf_counter()
        proc=subprocess.run([sys.executable,'-I','-S','-B','reader.py'],cwd=path,input=jobs,text=True,
                            capture_output=True,timeout=40)
        assert not proc.returncode,proc.stderr
        isolated=time.perf_counter()-start
        result=json.loads(proc.stdout)
    assert truth==result['answers']
    refs=[reference(book,laws,p) for p in b]
    alt=[reference(book,[1]*7,p) for p in b]
    assert refs==result['custom'] and alt==result["assume_last"]
    correct=[sum(x==y for x,y in zip(alt[j:j+64],refs[j:j+64])) for j in range(0,len(b),64)]
    return dict(id=i,complete=len(a),independent=len(a)//2,teacher_hold=native_hold,
                nested=len(b),assume_last=correct,wrong_rule_histories=sum(x!=y for x,y in zip(alt,refs)),
                isolated_seconds=isolated,run_seconds=result["run"],unpack_seconds=result["decoded"],
                direct_seconds=statistics.median(naive))

def actions(law):
    out=[]
    for v in law:
        out.append(((1,8),(8,1),(1,1),(8,8))[v])
    return tuple(out)
codes={actions(a) for a in itertools.product(range(4),repeat=7)}
assert len(codes)==16384
reports=[evaluate(json.loads(p.read_bytes())) for p in sorted((source/'raw').glob('*.json'))]
assert len(reports)==50
print("complete",sum(r["complete"] for r in reports),"teacher_hold",sum(r["teacher_hold"] for r in reports))
print("nested",sum(r["nested"] for r in reports),"wrong_rule_histories",sum(r["wrong_rule_histories"] for r in reports))
(source/'isolated.json').write_text(json.dumps(reports,indent=1))
