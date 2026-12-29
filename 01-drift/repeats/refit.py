"""Reconstruct every eligible transfer fit. Compare the numerical weights to the original records before interpreting outcomes."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parent
repo=root.parent/"what-random-tests-miss"
sys.path.insert(0,str(repo/"scripts"))
import run_paper1_prospective_signed_transfer as transfer

res=json.loads((repo/"receipts/paper1_prospective_transfer_results.json").read_text())
cfg=res["config"]
torch.set_num_threads(4)
out={}
matches=0
for row in res["rows"]:
    spec=transfer.build_group_spec(row["group"])
    seed=row["seed"]
    model,tr=transfer._train_model_cpu(row["arch"],spec,seed,steps=cfg["steps"],batch_size=cfg["batch_size"],seq_len=16,lr=cfg["lr"])
    blocks=model.block_mats().detach().double().numpy()
    v=torch.nn.functional.normalize(model.v0.detach().double(),dim=0).numpy()
    w=model.readout.weight.detach().double().numpy()
    b=model.readout.bias.detach().double().numpy()
    digest=hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in (blocks,v,w,b))).hexdigest()
    match=digest==row["signed_prediction"]["weights_sha256"]
    matches+=int(match)
    print(row["id"],tr["train_len_acc"],"match",match,digest,flush=True)
    g,meta=transfer.build_label_free_surgery_only(blocks,v.reshape(model.n_blocks,model.dh),seed=seed)
    for k,item in dict(m=model.full_mats_np(),v=v,w=w,bias=b,g=g,table=spec["table"],digest=digest).items():
        out[row["id"]+"_"+k]=item
print("exact weight matches",matches,"of",len(res["rows"]))
np.savez_compressed(root/"refit.npz",**out)
