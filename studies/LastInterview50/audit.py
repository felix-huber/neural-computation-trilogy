import json,time,statistics,itertools,platform
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from compile import match,challenge,infer,save,audit_packets
from successor import read
assert __debug__
U=range(70)
K=range(7)
def stable(p,y,g):
    x=np.zeros((len(p),70),dtype=int)
    z=np.zeros_like(x)
    for i,(a,b) in enumerate(zip(p,y,strict=True)):
        for t in a:
            x[i,t]=1
        z[i,[k*10+d for k,d in enumerate(b)]]=1
    w=(x.T@z)[:,g]
    deficit=w.diagonal()[:,None]-w
    shortest=deficit.copy()
    for k in U:
        shortest=np.minimum(shortest,shortest[:,k:k+1]+shortest[k:k+1,:])
    assert min(shortest.diagonal())==0
    cycle=deficit+shortest.T
    np.fill_diagonal(cycle,10**8)
    gap=int(cycle.min())
    best=int(w.trace())
    scores=[]
    for j in U:
        v=w.copy()
        v[j,j]=-10**8
        _,chosen=linear_sum_assignment(v,maximize=True)
        assert chosen[j]!=j
        scores.append(best-int(w[U,chosen].sum()))
    assert gap==min(scores)
    m=int(x.max())
    return dict(gap=gap,max_multiplicity=m,protected_digits=(gap-1)//(2*m),strict=gap>0)

def audit_one(path,proof,iso):
    row=json.loads(path.read_text())
    i=row['id']
    g=row['training_truth']
    assert read((Path('records')/f'{i}.bin').read_bytes())==(g,proof['laws'])
    release=row['native_outputs'][512:768]
    trace=row['eval_packets'][:256]
    def target(p):
        d={}
        for t in p:
            k,v=divmod(g[t],10)
            d[k]=v
        return [d[k] for k in K]
    bad=[j for j in range(256) if target(trace[j])!=release[j]]
    p=[trace[j][7:] for j in bad]
    a=[release[j] for j in bad]
    assert len(bad)==proof["ablations"]["failed_first"]["n"]
    errors=sum(sum(b!=c for b,c in zip(release[j],target(trace[j]))) for j in bad)
    assert match(p,a)==g
    all_p=[e[7:] for e in trace]
    assert match(all_p,release)==g
    controls=match(p,a[1:]+a[:1])
    crossed=row["cross"]
    regular=[target(c) for c in crossed]
    assert match(crossed,regular)==g
    assert len(set(tuple(j for j,c in enumerate(crossed) if t in c) for t in U))==70
    packet_loss=0
    for omit in range(18):
        sig=[tuple(j for j,c in enumerate(crossed) if j!=omit and t in c) for t in U]
        packet_loss+=len(set(sig))<70
    assert packet_loss==18
    start=time.perf_counter()
    installed=match(all_p,release)
    end=time.perf_counter()
    assert installed==g
    return dict(id=i,failed=len(p),errors=errors,rotation_hits=sum(t==u for t,u in zip(g,controls)),
                failed_gap=stable(p,a,g),all_gap=stable(all_p,release,g),
                cross_gap=stable(crossed,row["cross_replies"],g),archived_assignment=end-start,
                hold_native=iso['teacher_hold'],cores=row['core'],host=row['host'],seed=row['seed'])

def resolve(values,law):
    if not values:return -1
    return [values[0],values[-1],min(values),max(values)][law]
def check_rules():
    questions=challenge()
    assert all(len(q)==7 for q in questions)
    grouped=[[[x%10 for x in q if x//10==k] for k in K] for q in questions]
    for laws in itertools.product(range(4),repeat=7):
        def answer(q):
            return [resolve(values,law) for values,law in zip(grouped[questions.index(q)],laws)]
        assert infer(list(U),answer)==list(laws)
    assert 17+2*(70-18)>7*17
    print("All 16,384 composition programs identified by the five actual packets.")

def show():
    proof={r['id']:r for r in json.loads(Path("compilation.json").read_text())}
    iso={r['id']:r for r in json.loads(Path("isolated.json").read_text())}
    raw={r['id']:r for r in [json.loads(p.read_bytes()) for p in Path("raw").glob("*.json")]}
    rows=[audit_one(Path(f'raw/{i}.json'),proof[i],iso[i]) for i in sorted(raw)]
    assert len(set((x['cores'],x['host'],x['seed']) for x in rows))==len(rows)==50
    Path("audit.json").write_text(json.dumps(rows,indent=1))
    first=next(iter(raw.values()))
    print("whole maps", {k:sum(r["admit"][k] for r in raw.values()) for k in first["methods"]})
    print("budget",{k:sum(r["blind"][k]==r["training_truth"] for r in raw.values()) for k in first["blind"]})
    print("native", {k:sum(r["native"][k] for r in raw.values()) for k in first['native']})
    print("wrong-first, wrong digits, shifted hits, hold-native", [sum(r[k] for r in rows) for k in ("failed","errors","rotation_hits","hold_native")])
    for key in ('all_gap','failed_gap','cross_gap'):
        gaps=[r[key]['gap'] for r in rows]
        print(key,min(gaps),statistics.median(gaps),max(gaps),sum(g>0 for g in gaps))
    for k in sorted(set(r['cores'] for r in rows)):
        print(k,sum(r["hold_native"] for r in rows if r["cores"]==k))
    print("times in seconds, summed", {k:sum(r['timings'][k] for r in raw.values()) for k in first['timings']})
    print("direct, compiled, unpack, audit and export, transcript fit",sum(r["direct_seconds"] for r in iso.values()),sum(r["run_seconds"] for r in iso.values()),sum(r["unpack_seconds"] for r in iso.values()),sum(r['seconds'] for r in proof.values()),sum(r['archived_assignment'] for r in rows))
    print("nested, wrong-law hits, wrong-law hits by depth",sum(r['nested'] for r in iso.values()),sum(sum(r["assume_last"]) for r in iso.values()),[sum(r["assume_last"][j] for r in iso.values()) for j in range(5)])

if __name__=="__main__":
    check_rules()
    show()
