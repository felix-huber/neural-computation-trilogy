import repair as r
from repair import np,json,Path,world,C,idx,panels,translate,identify,adaptive
assert __debug__
r.data=np.load('formats.npz')
def stop(X,P,t):
    counts=np.zeros((len(X),len(C)),int)
    active=np.ones(len(X),bool)
    result=np.full(len(X),-1)
    cost=np.zeros(len(X),int)
    for col in P:
        counts+=X[:,col,None]!=C[None,:,col]
        cost+=active
        decisions=(counts<=t).sum(1)
        now=active&(decisions==1)
        result[now]=counts[now].argmin(1)
        active &= decisions>1
    return dict(correct=int((result==idx).sum()),wrong=int(((result!=idx)&(result>=0)).sum()),refuse=int((result<0).sum()),calls=int(cost.sum()),hist=np.bincount(cost).tolist())
def proposals(source):
    X=translate(source)
    e=(source!=world[:,0])
    row=dict(bad=e.reshape(3,100).sum(1).tolist(),a=adaptive(X))
    for d,P in panels.items():
        t=int(d)//2
        q=identify(X,P,t)
        errors=(X[:,P]!=world[:,P]).sum(1)
        q['inside']=int((errors<=t).sum())
        q['max']=int(errors.max())
        assert q['correct']==q['inside']
        row[str(len(P))]=q
    row['stop']=stop(X,panels['5'],2)
    if row['11']['max']<=2:assert row['stop']['correct']==300
    return row
res={}
for k in sorted(set(r.data.files)-{'anchors'}):
    v=proposals(r.decode(k,k))
    res[k]=v
    print(k,v['bad'],[(v[j]['correct'],v[j]['wrong']) for j in ('a','7','11','15','19','stop')],v['stop']['calls'])
for keys in (list(res),[s for s in res if s not in ['1111','0000']]):
    print(len(keys),{j:[sum(res[k][j][f] for k in keys)*(300 if f=='calls' and j!='stop' else 1) for f in ('correct','wrong','refuse','calls')] for j in ('a','7','11','15','19','stop')})
Path('sweep.json').write_text(json.dumps(res,indent=2))
