from serial import root, replay
import json
import numpy as np

def radii(a):
    return np.max(np.abs(np.linalg.eigvals(a.astype(np.float64))), axis=1)

for panel, archive, seed in (("serial","expanded",99991225),("transfer","transfer",2026122599)):
    with np.load(root / f"{archive}.npz", allow_pickle=False) as data:
        for line in (root / f"{panel}.jsonl").read_text().splitlines():
            r = json.loads(line)
            name = r["id"]
            m, g, v, w, b, table = [data[f"{name}_{a}"] for a in ("m","g","v","w","bias","table")]
            before, full = radii(m), radii(g)
            adjust = np.minimum(1.,np.maximum(1.,before)/full)
            if np.min(adjust) < 1.-1e-6:
                scaled = g * adjust[:,None,None]
                random, _ = replay(scaled,v,w,b,table,False,seed=seed)
                repeat = min(replay(scaled,v,w,b,table,True))
            else:
                random, repeat = r["g"][0], min(r["g"][1])
            print(json.dumps(dict(id=name,base=[r["m"][0],min(r["m"][1])],edit=[r["g"][0],min(r["g"][1])],guard=[random,repeat],radius=max(full),panel=panel)),flush=True)
