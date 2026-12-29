"""Evaluate constant input for every generator of every exported fit on CPU."""
import json
from pathlib import Path
import numpy as np
import torch
from gblock.commutant_law import build_label_free_surgery_only

torch.set_num_threads(1)
root = Path(__file__).resolve().parent
data = np.load(root/"expanded.npz",allow_pickle=False)
cap = 16384

def crossings(m, v, w, bias, table, dtype):
    mat, state, weight, offset = [torch.as_tensor(a,dtype=dtype) for a in (m,v,w,bias)]
    ng, d, _ = mat.shape
    powers = mat[:,None].expand(-1,512,-1,-1).clone()
    stride = 1
    while stride < 512:
        powers[:,stride:] = powers[:,stride:] @ powers[:,:-stride]
        stride *= 2
    state = state[None].expand(ng,-1)
    target = np.zeros(ng,dtype=int)
    indices = np.arange(ng)
    first = np.full(ng,cap+1)
    for start in range(0,cap,512):
        actual = powers @ state[:,None,:,None]
        state = actual[:,-1,:,0]
        scores = actual[...,0] @ weight.T + offset
        pred = scores.argmax(dim=-1).numpy()
        expected = np.empty((ng,512),dtype=int)
        for t in range(512):
            target = table[indices,target]
            expected[:,t] = target
        wrong = pred != expected
        for i in np.flatnonzero((first>cap) & wrong.any(axis=1)):
            first[i] = start + np.argmax(wrong[i])+1
        if np.all(first<=cap):
            break
    return first.tolist()

results={}
for name in sorted(k[:-2] for k in data if k.endswith("_m")):
    m,j,g,v,w,b,table,seed,n=[data[name+"_"+k] for k in ("m","j","g","v","w","bias","table","seed","n")]
    n=int(n)
    d=len(v)//n
    blocks=np.stack([m[:,i*d:(i+1)*d,i*d:(i+1)*d] for i in range(n)],axis=1)
    computed, meta=build_label_free_surgery_only(blocks,v.reshape(n,d),seed=int(seed))
    np.testing.assert_allclose(computed,g,rtol=1e-6,atol=1e-7)
    results[name]={}
    for key,mat in (("original",m),("joint",j),("guarded",g)):
        results[name][key]={str(bits):crossings(mat,v,w,b,table,precision) for bits,precision in [(32,torch.float32),(64,torch.float64)]}
assert len(results)==42
print(json.dumps(results,indent=2))
