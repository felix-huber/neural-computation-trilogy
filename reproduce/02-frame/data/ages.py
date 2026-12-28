import json, hashlib, math
from pathlib import Path
import numpy as np
from statistics import NormalDist
from fractions import Fraction
root=Path(__file__).resolve().parent
rec=root.parent/'receipts'
unified=json.loads((rec/'paper2_unified_4096_1m_hidden_intervention.json').read_text())
def rate(k,n):
 z=1.95996398454;p=k/n;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));m=p+z*z/(2*n)
 return dict(k=k,n=n,Wilson95=[max(0,(m-h)/(1+z*z/n)),min(1,(m+h)/(1+z*z/n))])
def audit(seed):
 r=unified['per_seed']['s'+str(seed)]
 n=4096
 rng=np.random.default_rng(50000+seed*997+n)
 perm=rng.permutation(n).astype(np.int32)
 rng.choice([-1.,1.],size=(n,64))
 pick=rng.choice(np.where(perm<32)[0],size=2,replace=False)
 assert pick.tolist()==r['randomized_protected_origins']
 a,b=map(int,perm[pick])
 init=np.argsort(perm).tolist()
 A,B=init[:],init[:]
 t=n
 def segment(length):
  nonlocal a,b,t
  for start in range(0,length,8192):
   count=min(8192,length-start)
   swap=rng.random(count)<.80
   ia=rng.integers(0,n,size=count,dtype=np.int32)
   ib=rng.integers(0,n-1,size=count,dtype=np.int32)
   ib=np.where(ib>=ia,ib+1,ib)
   rng.choice([-1.,1.],size=(int(sum(~swap)),64))
   for is_swap,x,y in zip(swap,ia.tolist(),ib.tolist()):
    if is_swap:
     a=y if a==x else x if a==y else a
     b=y if b==x else x if b==y else b
     A[x],A[y]=A[y],A[x]
     B[x],B[y]=B[y],B[x]
    else:
     while x in (a,b):x=(x+1)%n
     A[x]=B[x]=t
    t+=1
 segment(int(rng.integers(50,300)))
 assert t==r['t_hidden_early_intervention']
 u,v=[i for i in range(4) if i not in (a,b)][:2]
 A[u],A[v]=A[v],A[u]
 B[a],B[b]=B[b],B[a]
 t+=1
 segment(1000000)
 assert [a,b]==r['final_locations_after_1m_swaps'] and t==r['total_horizon']
 assert [A[a],A[b]]==[B[b],B[a]]==pick.tolist()
 assert t-1-max(pick)==r['min_true_payload_age']
 for stream in (A,B):
    ages=t-1-np.asarray(stream)
    assert (ages>=1000000).sum()==2
    print(seed, "median payload age",np.median(ages))
 assert all(r['all_registers_exact_twin'+label]=='4096/4096' for label in 'AB')
 return dict(seed=seed,protected_origins=pick.tolist(),final_locations=[a,b],oldest_ages_AB=[t-1-min(x) for x in [A,B]],initial_survivors_AB=[sum(v<n for v in x) for x in [A,B]],age_of_both_protected=[t-1-int(j) for j in pick],intervention_age=r['true_intervention_age'])
mid=json.loads((root/'midrun.json').read_text())
rows=[]
keys=['four_recent_writes_pair_exact','final_swap_only_pair_exact','query_free_pair_exact','value_threshold_gt198_unique','parity_only_distinguishes']
surv=[]
for s in mid['per_seed']:
 good=[x for x in s['tapes'] if x['mid_write_naturally_survived_1m']]
 assert all(x['true_mid_write_age']>=1000000 and x['targets_distinct'] for x in good)
 surv+=good
 rows.append(dict(seed=s['seed'],converged=True,survival=rate(len(good),len(s['tapes'])),correct=rate(sum(x['neural_pair_exact'] for x in good),len(good))))
for s in mid['failed_id_seeds_disclosed']:rows.append(dict(seed=s['seed'],converged=False,eval='not eligible'))
assert len(rows)==8 and len(surv)==43
out=dict(command='python3 data/ages.py',unified=[audit(s) for s in [17,29,43]],method='Replay zero-based birth timestamps using exact generator random draws, both interventions and write exclusions. Check against stored origins, end locations, horizon and minimum protected age. Original scorer queries every register. No new model evaluation. Ages are deterministic.',midrun=dict(seeds=rows,convergence=rate(len(mid['per_seed']),len(rows)),survival=rate(len(surv),mid['total_paired_tapes_drawn']),survivor_score=rate(sum(x['neural_pair_exact'] for x in surv),len(surv)),shortcuts={k:rate(sum(x[k] for x in surv),len(surv)) for k in keys},min_age=min(x['true_mid_write_age'] for x in surv),qualification='Archived tapes conditional on natural survival and converged seeds. Descriptive intervals, tapes within seeds correlated. Zeros measure diagnostic tests of query independence or uniqueness, not trainable competitors. Distinct targets on one shared stream defeat a query-free rule by construction. The aggregate record does not validate strength of each shortcut.'),falsifier='Any mismatch in protected origins or final locations, read coverage, surviving writes or paired targets.')
assert json.loads((root/'age.json').read_text())==out
print('Age and survival counts verified')
