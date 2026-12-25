import sys,json,hashlib,math
from pathlib import Path
import numpy as np
from statistics import median
sys.path.insert(0,'repeats')
from serial import replay

def wilson(x,n):
    z=1.95996398454
    p=x/n
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    c=p+z*z/(2*n)
    return [max(0,(c-h)/(1+z*z/n)),min(1,(c+h)/(1+z*z/n))]

def score(mat,inputs,seed):
    t,first=replay(mat,*inputs,False,seed=seed)
    reps=replay(mat,*inputs,True,seed=seed)
    assert 0<first<=t and min(reps)>0
    return [t,reps,first]

def eval_one(data,r,seed):
    name=r['id']
    m,*inp=[data[name+'_'+s] for s in ('m','v','w','bias','table')]
    base=score(m,inp,seed)
    assert base==r['m'],(name,base,r['m'])
    u,d,vt=np.linalg.svd(m.astype('float64'),full_matrices=False)
    assert d.min()>0
    out=dict(id=name,seed=int(name.split('_s')[-1].split('.')[0]),baseline=base,arms={})
    for a,w in [('orthogonal',u@vt),('spectral',m.astype('float64')/d[:,0,None,None])]:
        w=np.ascontiguousarray(w,dtype=np.float32)
        s=np.linalg.svd(w.astype('float64'),compute_uv=False)
        assert np.allclose(s if a=='orthogonal' else s[:,0],1,atol=2e-6,rtol=0)
        t,reps,first=score(w,inp,seed)
        out['arms'][a]=dict(t95=t,repeat=min(reps),repeats=reps,first_random=first,t95_ratio=t/base[0],repeat_ratio=min(reps)/min(base[1]),random_gain=t>base[0],reversal=t>base[0] and min(reps)<min(base[1]),random_censored=t==65537,repeat_censored=min(reps)==16385)
    print(name,flush=True)
    return out

def summary(rows,key):
    arms=[r['arms'][key] for r in rows]
    n=len(arms)
    g=sum(a['random_gain'] for a in arms)
    k=sum(a['reversal'] for a in arms)
    mat=np.array([[a['t95_ratio'],a['repeat_ratio']] for a in arms])
    vals=np.c_[mat,mat[:,0]-mat[:,1]]
    b=np.random.default_rng(31240).integers(n,size=(20000,n))
    ci=np.quantile(np.median(vals[b],axis=1),[.025,.975],axis=0)
    return dict(n=n,median={s:dict(estimate=float(np.median(vals[:,i])),paired95=ci[:,i].tolist()) for i,s in enumerate(['t95_ratio','repeat_ratio','within_fit_ratio_difference'])},random_gains=g,gain95=wilson(g,n),reversals=k,all95=wilson(k,n),among_gains95=wilson(k,g) if g else None,random_censored=sum(a['random_censored'] for a in arms),repeat_censored=sum(a['repeat_censored'] for a in arms),reversal_ids=[r['id'] for r in rows if r['arms'][key]['reversal']])

out={'command':'python3 controls/standard.py','methods':'Fixed post-training interventions only. For each original symbol matrix M=U diag(s) Vt use U Vt or M/max(s). SVD float64, replay float32. Decoder and start unchanged. No tuning. No fine-tuning, weight decay or training claims.','intervals':'20,000 paired model bootstrap percentile intervals for medians (same fit indices across arms and metrics); Wilson for fractions. Conditional descriptive intervals. Tasks share inputs. Fixed per-model paths, no independent repetitions per model. Ratios divide by unedited model, capped at random 65537 and repeat 16385 including censor sentinels. Difference of ratios is descriptive.','falsifier':'Replaying unchanged weights must reproduce every original crossing and every constant-path first error. A gain requires strictly later T95. A reversal additionally requires strictly earlier minimum on constants.','inputs':{f:hashlib.sha256((Path('repeats')/f).read_bytes()).hexdigest() for f in ['serial.py','serial.jsonl','expanded.npz','transfer.npz','transfer.jsonl']}}
for tag,kind,seed,n,h in [('development','expanded',99991225,42,210),('transfer','transfer',2026122599,17,93)]:
    rows=[json.loads(l) for l in Path('repeats',('serial' if tag=='development' else 'transfer')+'.jsonl').read_text().splitlines()]
    assert len(set(r['id'] for r in rows))==len(rows)==n and sum(len(r['m'][1]) for r in rows)==h
    with np.load(Path('repeats',kind+'.npz'),allow_pickle=False) as data:
        results=[eval_one(data,r,seed) for r in rows]
    out[tag]=dict(random_seed=seed,walks=128,constants=h,baseline_format='T95, per-move first errors, first random error',models=results,summary={a:summary(results,a) for a in ['orthogonal','spectral']})
    print(out[tag]['summary'],flush=True)
Path('standard.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
