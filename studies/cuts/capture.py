"""Read the actual inputs to Qwen's first and second attention output projections."""
import os,itertools,time,json
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch,transformers,numpy as np
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.manual_seed(121)
rev='ea3f2471cf1b1f0db85067f1ef93848e38e88c25'
root=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots'/rev
start=time.perf_counter()
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
m=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
m.requires_grad_(False)
assert all(p.device.type=='cpu' and not p.requires_grad for p in m.parameters())
class Done(Exception):pass
layers=m.model.layers
views={}
def hook(j):
    def save(mod,args):
        views[j]=args[0][:,-1].clone()
        if j==1:raise Done
    return save
def weights(mod,args,out):
    views['w']=out[1][:,:,-1,0].clone()
handles=[layers[i].self_attn.o_proj.register_forward_pre_hook(hook(i)) for i in [0,1]]
handles.append(layers[0].self_attn.register_forward_hook(weights))
@torch.inference_mode()
def run():
    labels=np.array(list(itertools.product(range(10),range(10),range(10),range(3),range(3))))
    signs='+-*'
    prompts=[f'>>> print((({a} {signs[p]} {b}) {signs[q]} {c}) % 10)\n' for a,b,c,p,q in labels]
    x=torch.tensor(tok(prompts,add_special_tokens=False)['input_ids'])
    changes=(x!=x[0]).any(0).nonzero().flatten().tolist()
    assert x.shape==(9000,17) and len(changes)==5 and changes[-1]<16 and len(torch.unique(x,dim=0))==len(x)
    outputs={k:[] for k in (0,1,'w')}
    for batch in x.split(96):
        views.clear()
        try:m.model(input_ids=batch,use_cache=False,output_attentions=True)
        except Done:pass
        for k in outputs:outputs[k].append(views[k])
    a,b,w=[torch.cat(s).numpy() for s in outputs.values()]
    assert w.min()>0 and a.shape==b.shape==(9000,896)
    np.savez('heads.npz',labels=labels,x=x.numpy(),first=a.reshape(-1,14,64),second=b.reshape(-1,14,64),fixed=w)
    meta=dict(seconds=time.perf_counter()-start,device='cpu',revision=rev,torch=torch.__version__,transformers=transformers.__version__,changes=changes,rows=len(x))
    Path('capture.json').write_text(json.dumps(meta,indent=2))
    print(meta)
run()
