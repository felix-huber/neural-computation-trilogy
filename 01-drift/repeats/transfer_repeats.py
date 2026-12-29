"""Repeat tests on retrained transfer fits. Fail closed if original numerical weights differ."""
import json, hashlib, sys
import numpy as np
from serial import replay,root
from gblock.commutant_law import build_label_free_surgery_only
src=json.loads((root.parent/"what-random-tests-miss/receipts/paper1_prospective_transfer_results.json").read_text())
data=np.load(root/("refit.npz" if "--refit" in sys.argv else "transfer.npz"),allow_pickle=False)
assert len(src["rows"])==17
for r in src["rows"]:
    name=r["id"]
    m,v,w,b,table,g=[data[name+"_"+a] for a in ("m","v","w","bias","table","g")]
    d=len(v)//2
    blocks=np.stack([m[:,:d,:d],m[:,d:,d:]],axis=1)
    assert not np.any(m[:,:d,d:]) and not np.any(m[:,d:,:d])
    digest=hashlib.sha256(b"".join(np.ascontiguousarray(x,dtype=np.float64).tobytes() for x in (blocks,v,w,b))).hexdigest()
    assert digest==r["signed_prediction"]["weights_sha256"],(name,digest)
    computed,_=build_label_free_surgery_only(blocks,v.reshape(2,d),seed=r["seed"])
    np.testing.assert_allclose(computed,g,rtol=1e-6,atol=1e-7)
    out={"id":name}
    for arm,mat,orig in [("m",m,"before_surgery"),("g",g,"label_free_certified_abstain")]:
        t95,first=replay(mat,v,w,b,table,False,seed=src["config"]["eval_seed"])
        assert t95==r["evals"][orig]["first_crossing_95"],(name,t95,orig)
        out[arm]=[t95,replay(mat,v,w,b,table,True),first]
    print(json.dumps(out),flush=True)
