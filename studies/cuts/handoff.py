"""Paired causal sweep on a copy task with a constant final token."""
import json,os,itertools,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch,transformers,numpy as np
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
rev=json.loads(Path('capture.json').read_text())['revision']
root=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots'/rev
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
m=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
m.requires_grad_(False)
assert all(p.device.type=='cpu' and not p.requires_grad for p in m.parameters())
digits=torch.tensor([tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)])
grid=np.array(list(itertools.product(range(10),range(5),range(10))))
rows=grid[np.random.default_rng(451).choice(len(grid),192,replace=False)]
a,b,c=rows.T
# Two arithmetic-free examples, then echo a fresh integer.
def tokens(B):
    texts=[f'>>> print({i})\n{i}\n>>> print({k})\n{k}\n>>> print({j})\n' for i,j,k in zip(a,B,c)]
    return torch.tensor(tok(texts,add_special_tokens=False)['input_ids'])
x=tokens(b)
y=tokens(b+5)
assert torch.all((x!=y).sum(1)==1) and torch.equal(x[:,-1],y[:,-1])
@torch.inference_mode()
def run():
    report={}
    all_logits={}
    for depth in (1,4,8,12,16,20,23,24):
        def patch(mod,args):
            z=args[0].clone()
            v=z[24:48].clone()
            z[48:72,-1]=v[:,-1]
            z[72:,:-1]=v[:,:-1]
            return (z,)
        node=m.model.layers[depth] if depth<24 else m.model.norm
        handle=node.register_forward_pre_hook(patch)
        data=[]
        try:
            for i,j in zip(x.split(24),y.split(24)):
                state=m.model(input_ids=torch.cat([i,j,i,i]),use_cache=False,output_attentions=True).last_hidden_state[:,-1]
                logits=state@m.lm_head.weight[digits].T
                data.append(logits.reshape(4,24,10).numpy())
        finally:handle.remove()
        values=np.concatenate(data,axis=1)
        all_logits[str(depth)]=values
        p,q,r,s=values.argmax(2)
        good=(p==b)&(q==b+5)
        report[depth]=dict(both=int(good.sum()),n=len(p),changed=int((p!=q).sum()),right=int((p==b).sum()+(q==b+5).sum()),
            last=int((good&(r==q)).sum()),prefix=int((good&(s==q)).sum()),last_keeps=int((good&(r==p)).sum()),prefix_keeps=int((good&(s==p)).sum()))
        print(depth,report[depth])
        Path('handoff.json').write_text(json.dumps(report,indent=2))
        np.savez('handoff.npz',rows=rows,x=x.numpy(),y=y.numpy(),**all_logits)
run()
