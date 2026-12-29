import numpy as np,itertools,json
from pathlib import Path
assert __debug__
def grid():
    u,v=np.indices((10,10))
    return np.array([(((a+u)+(b+v)),((a+u)-(b+v)),((a+u)*(b+v)))[op]%10 for op in range(3) for a in range(10) for b in range(10)]).reshape(300,100)
world=grid()
C,idx=np.unique(world,axis=0,return_inverse=True)
assert C.shape==(120,100)
i,j=np.triu_indices(120,1)
different=(C[i]!=C[j]).astype('int16').T
def choose():
    rng=np.random.default_rng(1281)
    panels={}
    for D in (3,5,7,9):
        shortest=999
        for rep in range(300):
            panel=[0]
            count=different[0].copy()
            while count.min()<D:
                scores=different[:,count<D].sum(1)
                scores[panel]=-1
                col=rng.choice(np.flatnonzero(scores==scores.max())).item()
                count+=different[col]
                panel.append(col)
            if len(panel)<shortest:
                shortest=len(panel)
                panels[D]=panel
            if len(panel)==D+3:break
        print('distance',D,panels[D],flush=True)
    return panels
if __name__=='__main__':
    Path('panels.json').write_text(json.dumps(choose(),indent=2))

