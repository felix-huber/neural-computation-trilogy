from probe import C,idx,world,different
from pathlib import Path
import numpy as np,json
assert __debug__
data=np.load("bridge.npz")
def decode(key,train):
    X=data[train]
    matrix=np.linalg.pinv(X[1:32].astype(float)-X[0]).astype('f')
    scale=np.max(abs(matrix),0)/127
    Q=np.rint(matrix/scale).astype('int8')
    y=(data[key][32:]-X[0])@(Q*scale)
    fields=[]
    for col in data['anchors'][1:].T:
        codes=y[:,col!=0]
        fields.append(np.r_[0,col[col!=0]][np.column_stack([1-codes.sum(1),codes]).argmax(1)])
    a,b,c,i,j=fields
    f=lambda i,a,b:np.choose(i,[a+b,a-b,a*b])
    return (f(j,f(i,a,b),c)+7)%10
def translate(T):
    k,a,b=np.indices((3,10,10)).reshape(3,-1,1)
    u,v=np.indices((10,10)).reshape(2,1,-1)
    return T.reshape(3,10,10)[k,(a+u)%10,(b+v)%10]
def identify(X,cols,radius):
    M=X[:,cols] if np.ndim(cols)==1 else np.take_along_axis(X,cols,axis=1)
    targets=C[:,cols].T[None,:,:] if np.ndim(cols)==1 else C[:,cols].transpose(1,2,0)
    cost=(M[:,:,None]!=targets).sum(1)
    selected=cost.argmin(1)
    take=(cost<=radius).sum(1)==1
    return dict(correct=int((take&(selected==idx)).sum()),wrong=int((take&(selected!=idx)).sum()),refuse=int((~take).sum()),calls=int(M.shape[1]))
def adaptive(X):
    return identify(X,np.column_stack([np.zeros(300,int),np.ones(300,int),10+(X[:,0]!=0)]),0)
def repeat(X):
    votes=np.stack([X]*3)
    a=adaptive(np.median(votes,axis=0).astype(int))
    a['calls']*=3
    return a
panels=json.loads(Path('panels.json').read_text())
d0=[0,1,10,11]
records={}
for d,P in panels.items():
    distance=different[P].sum(0)
    assert distance.min()==int(d) and len(P)==2*int(d)+1 and len(P)==len(set(P))
    records[d]=int((distance==int(d)).sum())
assert np.array_equal(C[idx],world)
T=world[:,0].copy()
sources=dict(exact=T,packed=decode('base','base'),unrefit=decode('tight','base'),refit=decode('tight','tight'),raw=(data['base_scores'][32:].argmax(1)+7)%10)
results={}
for name,source in sources.items():
    X=translate(source)
    e=np.where(source!=T)[0]
    row=dict(bad_cells=len(e),by_operator=np.bincount(e//100,minlength=3).tolist(),adaptive=adaptive(X),repeat3=repeat(X),square=identify(X,d0,0))
    for d,P in panels.items():row[str(len(P))]=identify(X,P,(int(d)-1)//2)
    results[name]=row
    print(name,row)
assert results['refit']['adaptive']['correct']==280 and results['packed']['adaptive']['correct']==300
P=panels['3']
tests=0
for position in range(7):
    for step in range(1,10):
        X=world.copy()
        X[:,P[position]]=(X[:,P[position]]+step)%10
        assert identify(X,P,1)['correct']==300
        tests+=300
i,j=np.triu_indices(120,1)
k=np.where(different[P].sum(0)==3)[0][0]
a,b=C[i[k]][P].copy(),C[j[k]][P]
ii=np.where(a!=b)[0]
a[ii[:2]]=b[ii[:2]]
assert (a!=b).sum()==1 and (a!=C[i[k]][P]).sum()==2
res=dict(minimum_pairs=records,results=results,one_fault=tests,two_fault=dict(original=int(i[k]),wrong=int(j[k]),received=a.tolist()))
Path('repair.json').write_text(json.dumps(res,indent=2))

