from train import torch,Model,seeds
from pathlib import Path
import numpy as np
@torch.inference_mode()
def get(seed):
    m=Model("C")
    m.load_state_dict(torch.load(f"C{seed}.pt",weights_only=True,map_location="cpu"))
    return m.cpu().eval()
def step(m,state,x):
    ids=torch.full((2,1),x,dtype=torch.long)
    z=torch.nn.functional.normalize(m.emb(ids//10+256)+m.emb(ids%10+263),dim=-1,eps=1e-8)
    return m.blocks[0].save(z,state)
@torch.inference_mode()
def export(seed):
    m=get(seed)
    g=float(m.blocks[0].gamma.sigmoid())
    assert 0<g<1
    atoms=[step(m,None,x)[0][0].numpy() for x in range(70)]
    A=np.array(atoms)
    assert np.abs(A).max()+16*g <16
    with open(f"{seed}.dat","wb") as w:
        np.array(g,dtype=np.float32).tofile(w)
        A.tofile(w)
    return m
if __name__=="__main__":
    for seed in seeds:export(seed)

