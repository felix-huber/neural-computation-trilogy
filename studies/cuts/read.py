"""Calibrate unrelated to handoff labels. Test the identical 384 prompts."""
import json,os,itertools,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch,transformers,numpy as np
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
rev=json.loads(Path('capture.json').read_text())['revision']
root=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots'/rev
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
m=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
m.requires_grad_(False)
assert all(p.device.type=='cpu' and not p.requires_grad for p in m.parameters())
data=np.load('handoff.npz')
test=torch.tensor(np.concatenate([data['x'],data['y']]))
labels=np.r_[data['rows'][:,1],data['rows'][:,1]+5]
used=set(map(tuple,data['rows'][:,[0,2]]))
pool=[(a,b,c) for a,c in itertools.product(range(10),repeat=2) if (a,c) not in used for b in range(10)]
assert len(pool)>=10
texts=[f'>>> print({i})\n{i}\n>>> print({k})\n{k}\n>>> print({j})\n' for i,j,k in pool]
cal=torch.tensor(tok(texts,add_special_tokens=False)['input_ids'])
tokens=torch.cat([cal,test])
assert torch.unique(tokens,dim=0).shape==tokens.shape
@torch.inference_mode()
def run():
    parts=[]
    def record(module,args):parts.append(args[0][:,-1].clone())
    hooks=[l.register_forward_pre_hook(record) for l in [*m.model.layers,m.model.norm]]
    views=[]
    for batch in tokens.split(96):
        parts.clear()
        m.model(input_ids=batch,use_cache=False,output_attentions=True)
        views.append(torch.stack(parts).numpy())
    for h in hooks:h.remove()
    X=np.concatenate(views,axis=1).astype(float)
    out={}
    for d,H in enumerate(X):
        test_h=H[len(pool):]
        stats={}
        for n in sorted(set([10,len(pool)])):
            h=H[:n]
            y=np.eye(10)[np.array(pool)[:n,1]]
            mu=h.mean(0)
            w=np.linalg.pinv(h-mu,rcond=1e-6)@(y-.1)
            pred=((test_h-mu)@w).argmax(1)
            stats[n]=int((pred==labels).sum())
        out[d]=stats
    print(len(pool),out)
    Path('read.json').write_text(json.dumps(dict(contexts=pool,results=out),indent=2))
    np.savez('read.npz',labels=labels,views=X.astype('f'))
run()
