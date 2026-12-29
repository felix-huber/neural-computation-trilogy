import json, random, sys, time, platform
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import scipy
from net import Model,t,grid,norm
t.set_grad_enabled(False)
assert __debug__
out=Path('raw')
out.mkdir(exist_ok=True)
K=range(7)
U=range(70)

def crossed():
    rows=[[] for _ in range(18)]
    for i in K:
        pairs=[(17,i)]+[((i+j)%17,(i-j)%17) for j in range(1,9)]
        a,b=pairs.pop(4)
        for digit,targets in enumerate(pairs+[(a,),(b,)]):
            for r in targets:
                rows[r].append(10*i+digit)
    assert all(len(row)==7 for row in rows)
    signatures={tuple(i for i,row in enumerate(rows) if x in row) for x in U}
    assert len(signatures)==70
    return rows

def opaque_schedule(rng,n):
    data=[]
    for _ in range(n):
        tokens=rng.sample(U,70)
        data.extend(tokens[i:i+7] for i in range(0,70,7))
    return data

def legal_schedule(rng,inv):
    digit_order=[rng.sample(range(10),10) for _ in K]
    rename=lambda y: inv[10*(y//10)+digit_order[y//10][y%10]]
    groups=[rng.sample(list(map(rename,row)),7) for row in crossed()]
    return rng.sample(groups,len(groups))

def source_indices(book,packet):
    return [book[i] for i in packet]

def ref(writes):
    d=[-1]*7
    for v in writes:
        d[v//10]=v%10
    return d

def responses(model,bases,edits,cmd):
    data=[[[u%10,u//10,0] for u in a]+[[u%10,u//10,1] for u in b]+[[10,k,op] for k in K] for a,b,op in zip(bases,edits,cmd,strict=True)]
    tx=t.tensor(data,device="cpu")
    empty=t.empty((0,21),dtype=t.long)
    result=[]
    for batch in tx.split(64):
        x,mask=model.embed(empty,batch)
        h=model.loop(x,mask,[len(batch)]*2)
        result+=model.digit(norm(h[:,14:])).argmax(-1).tolist()
    return result

def ask(model,book,packets):
    edits=[source_indices(book,p) for p in packets]
    return responses(model,edits,edits,[3]*len(edits))

def decode(packets,readings):
    a=np.zeros((len(packets),70),dtype=np.int32)
    b=a.copy()
    for i,(p,r) in enumerate(zip(packets,readings,strict=True)):
        a[i,p]=1
        b[i,[10*k+r[k] for k in K]]=1
    score=a.T@b
    return linear_sum_assignment(score,maximize=True)[1].tolist(),score.argmax(1).tolist()

def identity_test(book,proposal):
    if len(set(proposal))!=70:
        return False
    inv=[proposal.index(i) for i in U]
    for row in crossed():
        actual=[book[inv[x]] for x in row]
        if sorted(actual)!=row:
            return False
    return True

def execute(i):
    mode,host,mixed,seed=grid[i]
    assert mixed==0
    start=time.perf_counter()
    model=Model(mode,host)
    model.load_state_dict(t.load(Path(sys.argv[1])/'weights'/f'{i}.pt',map_location='cpu',weights_only=True))
    model.eval()
    loaded=time.perf_counter()
    rng=random.Random(74109+i)
    book=rng.sample(U,70)
    inv=[book.index(x) for x in U]
    packets=opaque_schedule(rng,64)
    t0=time.perf_counter()
    replies=ask(model,book,packets)
    t1=time.perf_counter()
    proposal,ind=decode(packets,replies)
    t2=time.perf_counter()
    cross=legal_schedule(rng,inv)
    control=opaque_schedule(rng,1)*64
    rr=ask(model,book,control)
    tc=time.perf_counter()
    rc=ask(model,book,cross)
    cross_guess,_=decode(cross,rc)
    td=time.perf_counter()
    exact=[ref(source_indices(book,p)) for p in packets]
    clean=[[v if v>=0 else 0 for v in row] for row in exact]
    digits=[rng.sample(range(10),10) for k in K]
    legal_repeats=[rng.sample([inv[10*k+digits[k][j]] for k in K],7) for j in range(10)]
    legal_repeats+=legal_repeats[:8]
    rrep=ask(model,book,legal_repeats)
    blind={str(n):decode(packets[:n],replies[:n])[0] for n in (40,80,160,320,640)}
    methods=dict(blind=proposal,independent=ind,repeated=decode(control,rr)[0],
                 shuffled=decode(packets,rng.sample(replies,len(replies)))[0],
                 truthful=decode(packets,clean)[0],crossed=cross_guess,
                 legal_repeat=decode(legal_repeats,rrep)[0])
    task=random.Random(100021+i)
    base=[task.sample([10*k+task.randrange(10) for k in K],7) for _ in range(512)]
    edits=[[task.randrange(70) for _ in K] for _ in range(512)]
    u=time.perf_counter()
    actual=responses(model,base*2,edits*2,[2]*512+[3]*512)
    v=time.perf_counter()
    release=[ref(a+b) for a,b in zip(base,edits)]
    rollback=list(map(ref,base))
    ok0=[a==b for a,b in zip(actual[:512],rollback)]
    ok1=[a==b for a,b in zip(actual[512:],release)]
    expected={name:identity_test(book,g) for name,g in methods.items()}
    assert all(expected[name]==(g==book) for name,g in methods.items())
    data=dict(id=i,core=mode,host=host,seed=seed,blind=blind,methods=methods,admit=expected,
              training_truth=book,packets=packets,replies=replies,exact=clean,
              cross=cross,cross_replies=rc,legal_repeat=legal_repeats,legal_replies=rrep,
              native=dict(rollback=sum(ok0),release=sum(ok1),both=sum(x and y for x,y in zip(ok0,ok1))),
              eval_packets=[[inv[x] for x in a+b] for a,b in zip(base,edits)],native_outputs=actual,
              timings=dict(load=loaded-start,blind=t1-t0,assign=t2-t1,cross=td-tc,native=v-u))
    (out/f'{i}.json').write_text(json.dumps(data,separators=(',',':')))
    print(i,mode,seed,host,data['native']['both'],[sum(x==y for x,y in zip(methods[name],book)) for name in methods],flush=True)

print(platform.platform(),sys.version,t.__version__,np.__version__,scipy.__version__,flush=True)
for i,(_,_,mixed,_) in enumerate(grid):
    if not mixed:
        execute(i)
