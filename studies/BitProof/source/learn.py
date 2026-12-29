from world import *
import torch
from torch import nn
import json
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

def masks(B,g):
    # All XORs of the 21 same/different indicators. Select by sparsity then index.
    X=features(B)@(1<<np.arange(21,dtype=np.uint32))
    vals=[]
    for j in range(0,1<<21,1<<15):
        m=np.arange(j,j+(1<<15),dtype=np.uint32)
        for group in g:
            m=m[(np.bitwise_count(m[:,None]&X[group])%2).sum(1)==2]
            if not len(m):break
        vals.extend(map(int,m))
    best=min(vals,key=lambda i:(i.bit_count(),i))
    return dict(n_solutions=len(vals),mask=best,edges=[edges[i] for i in range(21) if best>>i&1])

def net(seed,family,inputs,g,train):
    torch.manual_seed(seed)
    X=torch.from_numpy(inputs.astype(np.float32))
    model=nn.Sequential(nn.Linear(X.shape[1],32),nn.Tanh(),nn.Linear(32,1))
    optimizer=torch.optim.Adam(model.parameters(),lr=0.025)
    indices=torch.tensor(g[train])
    for step in range(300):
        scores=model(X[indices]).squeeze(-1)
        # Penalize every 1:3 or 0:4 split without assigning any target class label.
        s=scores.sort(dim=1).values
        loss=(torch.relu(1+s[:,1])+torch.relu(1-s[:,2])).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if loss.item()==0:break
    with torch.no_grad():tag=(model(X).squeeze(1)>0).numpy()
    ok=tag[g].sum(axis=1)==2
    return dict(seed=seed,features=family,train_correct=int(ok[train].sum()),
        unseen_correct=int(ok[~train].sum()),steps=step+1,tag=tag.tolist(),
        bytes=4*sum(p.numel() for p in model.parameters()))
def run():
    n=10
    A=make(n)
    B=A[:,ids(S,n)]
    amb,_,_=census(n,A,S)
    # Derive the hard sets from possible received words, not parameter names.
    g=np.array(sorted(c for c in amb if len(c)==4))
    assert {tuple(row) for row in g}=={tuple(row) for row in groups(n)}
    design_result,design_ms=timed(lambda:design(n,g))
    solution,search_ms=timed(lambda:masks(B,g))
    mask=(solution['mask']>>np.arange(21))&1
    assert score(B,g,mask)==25
    solution.update(classify(A,amb,features(B)@mask%2))
    order=np.random.default_rng(3117).permutation(len(g))
    results=[]
    symbolic_folds=[]
    for fold in range(5):
        train=order%5!=fold
        learned=masks(B,g[train])
        m=(learned['mask']>>np.arange(21))&1
        rules=design(n,g[train])['found']
        i,x,y=rules[0]
        out=(A[:,0]==A[:,10*x+y])
        symbolic_folds.append(dict(fold=fold,mask=learned['mask'],xor_hits=score(B,g[~train],m),
             found=rules,probe_hits=int(np.sum(out[g[~train]].sum(1)==2))))
    # Paired neural intervention. Same initialization and objective. Each fold
    # independently selects the identical location without its held-out quartets.
    i,x,y=design_result['found'][0]
    assert all(f['found']==design_result['found'] for f in symbolic_folds)
    s=list(S); s[i]=(x,y)
    moved=A[:,ids(s,n)]
    new_amb,_,_=census(n,A,s)
    for name,X in [('onehot',np.eye(10)[B].reshape(len(B),-1)),('equality',features(B)),
                   ('moved-onehot',np.eye(10)[moved].reshape(len(B),-1)),('moved-equality',features(moved))]:
        for seed in (101,202,303,404,505):
            for fold in (-1,0,1,2,3,4):
                train=order%5!=fold
                row,ms=timed(lambda:net(seed,name,X,g,train))
                tag=np.array(row.pop('tag'))
                row.update(fold=fold,train_ms=ms,**classify(A,new_amb if name.startswith('moved') else amb,tag))
                results.append(row)
    transfer={}
    for n in (6,8,10,12,14,16,18,22,26):
        g=groups(n)
        if n%4==0:continue
        X=make(n)[:,ids(S,n)]
        change=list(S)
        change[1]=(0,n//2)
        Y=make(n)[:,ids(change,n)]
        rc=0
        for rep in range(32):
            perm=np.random.default_rng(rep+77).permutation(n)
            assert np.array_equal(features(X),features(perm[X]))
            assert np.array_equal(Y[:,0]==Y[:,1],perm[Y[:,0]]==perm[Y[:,1]])
            rc+=int(np.sum((((perm[X[:,0]]-perm[X[:,1]])%2)[g].sum(1)==2)))
        transfer[n]=dict(n=len(g),mask=score(X,g,mask),renamed_derivative=rc,
                renamed_trials=len(g)*32,design=int(np.sum((Y[:,0]==Y[:,1])[g].sum(1)==2)))
    return dict(symbolic_folds=symbolic_folds,design=design_result,design_ms=design_ms,xor=solution,search_ms=search_ms,
        neural=results,transfer=transfer)
if __name__=='__main__':print(json.dumps(run(),indent=2))
