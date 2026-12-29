from probe import C,different
import json,numpy as np
from pathlib import Path
assert __debug__
points=np.arange(100)
parity=2*(points//10%2)+points%2
bins=[points[parity==i] for i in range(4)]
assert different.sum(0).min()==50
rng=np.random.default_rng(51589)
panels={}
for t in range(1,25):
    size=4*t+3
    for attempt in range(1,20001):
        panel=np.concatenate([rng.choice(b,t+int(i!=3),replace=False) for i,b in enumerate(bins)])
        hist=different[panel].sum(0)
        if hist.min()==2*t+1:
            panels[str(t)]=panel.tolist()
            print(t,attempt,int(hist.min()),flush=True)
            break
    else:print('miss',t)
Path('sharp.json').write_text(json.dumps(panels))

