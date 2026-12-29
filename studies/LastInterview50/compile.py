import json,time,math,random,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
K=range(7)
U=range(70)

def match(packets,outputs):
    scores=np.zeros((70,70),dtype=int)
    for packet,resp in zip(packets,outputs,strict=True):
        for k,d in enumerate(resp):
            for token in packet:
                scores[token,k*10+d]+=1
    return linear_sum_assignment(-scores)[1].tolist()

def audit_packets(candidate):
    rows=[[] for _ in range(18)]
    for sym,event in enumerate(candidate):
        k,d=divmod(event,10)
        if d<8:
            gap=d+(d>=4)
            r=(k+gap)%17
            s=(k-gap)%17 if gap else 17
            rows[r].append(sym)
            rows[s].append(sym)
        else:
            rows[(k+(4 if d==8 else -4))%17].append(sym)
    return rows

def audit(answer,candidate):
    if sorted(candidate)!=list(U):
        return False
    return all(answer(packet)==sorted(candidate[x] for x in packet) for packet in audit_packets(candidate))

def challenge():
    jobs=[(k,[1,8]) for k in K]+[(k,[8,1]) for k in K]
    groups=[jobs[i:i+3] for i in range(0,len(jobs),3)]
    result=[]
    for group in groups:
        packet=[k*10+d for k,t in group for d in t]
        packet.extend(k*10+4 for k in K if k not in dict(group))
        result.append(packet[:7])
    return result

def infer(candidate,ask):
    inv=[candidate.index(x) for x in U]
    observed=[[] for k in K]
    for row in challenge():
        results=ask([inv[e] for e in row])
        for k in K:
            if sum(v//10==k for v in row)>1:
                observed[k].append(results[k])
    return [[(1,8),(8,1),(1,1),(8,8)].index(tuple(row)) for row in observed]

def save(book,laws):
    pool=list(U)
    rank=0
    for v in book:
        rank=rank*len(pool)+pool.index(v)
        pool.remove(v)
    return (rank*16384+sum(v<<(2*k) for k,v in enumerate(laws))).to_bytes(44,"little")

def policy(values,law):
    return [values[0],values[-1],min(values),max(values)][law]

def compile_one(row):
    i=row['id']
    book=row['training_truth']
    def oracle(p):
        return sorted(book[t] for t in p)
    laws=random.Random(92023+i).choices(range(4),k=7)
    def referee(p):
        vals=[[book[t]%10 for t in p if book[t]//10==k] for k in K]
        return [policy(v,laws[k]) if v else -1 for k,v in enumerate(vals)]
    blind=row['methods']['blind']
    assert match(row['packets'],row['replies'])==blind
    assert audit(oracle,blind)
    assert len(set(tuple(r for r,p in enumerate(audit_packets(blind)) if t in p) for t in U))==70
    t=time.perf_counter()
    assert audit(oracle,blind)
    acquired=infer(blind,referee)
    assert acquired==laws
    (Path('records')/f'{i}.bin').write_bytes(save(blind,acquired))
    invest=time.perf_counter()-t
    for a,b in itertools.combinations(U,2):
        bad=blind.copy()
        bad[a],bad[b]=bad[b],bad[a]
        assert not audit(oracle,bad)
    old=row['eval_packets']
    native=row['native_outputs'][512:]
    truth=[[next(book[x]%10 for x in reversed(pair) if book[x]//10==k) for k in K] for pair in old]
    bad=[i for i in range(512) if native[i]!=truth[i]]
    r=dict(id=i,laws=laws,seconds=invest,errors=len(bad),
           honest_pairs=sum(a==b for a,b in zip(row['replies'],row['exact'])),ablations={})
    for name,ids in [('all',range(512)),('failed',bad),('failed_first',[j for j in bad if j<256]),
                     ('unfiltered_first',range(256)),('failed_second',[j for j in bad if j>=256])]:
        p=[old[j][7:] for j in ids]
        y=[native[j] for j in ids]
        guess=match(p,y)
        ok=audit(oracle,guess)
        assert ok==(guess==book)
        if name in ('failed_first','unfiltered_first'):
            assert ok and save(guess,acquired)==(Path("records")/f'{i}.bin').read_bytes()
            if name=='failed_first':
                (Path('records')/f'{i}.bin').write_bytes(save(guess,infer(guess,referee)))
        r['ablations'][name]=dict(n=len(ids),entries=sum(x==y for x,y in zip(guess,book)),ok=ok)
    r['wrong_digits']=sum(x!=y for j in bad for x,y in zip(native[j],truth[j]))
    assert len(bad)==512-row['native']['release']
    return r

if __name__=="__main__":
    assert __debug__
    Path("records").mkdir(exist_ok=True)
    records=[compile_one(json.loads(p.read_bytes())) for p in sorted(Path('raw').glob('*.json'))]
    assert len(records)==50
    Path("compilation.json").write_text(json.dumps(records,indent=1))
    print(sum(r['errors'] for r in records),sum(r['wrong_digits'] for r in records))
    print({k:sum(r["ablations"][k]["ok"] for r in records) for k in records[0]["ablations"]})
