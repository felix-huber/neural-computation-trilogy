import repair as r
from repair import np,json,Path,world,C,idx,panels,translate,identify,adaptive
assert __debug__
r.data=np.load('formats.npz')
keys=sorted(set(r.data.files)-{'anchors'})
X=np.stack([translate(r.decode(k,k)) for k in keys])
P=panels['5']
def vote(J):
    counts=np.eye(10,dtype='int16')[J].sum(0)
    return counts.argmax(-1),((counts==counts.max(-1,keepdims=True)).sum(-1)>1)
def match(J):
    out=[]
    for T in J:
        v=identify(T,P,2)
        out.append([v[k] for k in ['correct','wrong','refuse']])
    return np.array(out)
def consensus(J):
    out=[]
    for ex in J:
        y,ties=vote(ex)
        steps=np.column_stack([np.zeros(300,int),np.ones(300,int),10+(y[:,0]!=0)])
        multiple=np.take_along_axis(ties,steps,axis=1).any(1)
        cost=(np.take_along_axis(y,steps,axis=1)[:,:,None]!=C[:,steps].transpose(1,2,0)).sum(1)
        choose=(cost.min(1)==0)&~multiple
        good=cost.argmin(1)==idx
        out.append([int((choose&good).sum()),int((choose&~good).sum()),int((~choose).sum())])
    return np.array(out)
results={}
def add(name,arr):
    assert (arr.sum(1)==300).all()
    results[name]=arr.tolist()
    print(name,arr.sum(0),arr[:,0].min(),arr[:,0].max())
A=np.arange(16)
add('one_frame',match(X))
for name,order in [('consecutive',np.arange(11)),('gray',np.arange(11)^(np.arange(11)>>1)),('paired',np.arange(11)%2*15)]:
    z=X.copy()
    for col,mask in zip(P,order):z[:,:,col]=X[A^mask,:,col]
    add(name,match(z))
for name,order in [('repeat',[0,0,0]),('rotate',[0,1,2]),('complement',[0,15,3]),('all',range(16))]:
    add(name,consensus([X[k^np.array(order)] for k in A]))
out=[]
for k in range(16):
    for l in range(k+1,16):
        for h in range(l+1,16):
            arr=consensus([X[[k,l,h]]])[0]
            out.append([k,l,h,*arr.tolist()])
print('all triples',len(out),np.array(out)[:,3:].sum(0),sum(v[3]==300 for v in out))
results['triples']=out
Path('cross.json').write_text(json.dumps(results,indent=2))
