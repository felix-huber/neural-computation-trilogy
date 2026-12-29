import os,itertools,time,json
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch,transformers,numpy as np
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.manual_seed(581)
rev="ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
root=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots'/rev
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
m=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32).cpu().eval()
m.requires_grad_(False)
assert all(p.device.type=='cpu' and not p.requires_grad for p in m.parameters())
class End(Exception):pass
h=[]
def capture(module,args):
    h.append(args[0][:,-1].clone())
    raise End
m.model.layers[0].post_attention_layernorm.register_forward_pre_hook(capture)
anchors=[r for r in itertools.product(range(10),range(10),range(10),range(3),range(3)) if sum(bool(i) for i in r)<=1]
queries=[(a,b,7,p,1) for p,a,b in itertools.product(range(3),range(10),range(10))]
assert len(anchors)==32 and not set(anchors)&set(queries)
def text(bits,row):
    a,b,c,i,j=row
    l,r,s,t=[' ' if v else '' for v in bits]
    return f'>>> print((({a}{l}{"+-*"[i]}{r}{b}){s}{"+-*"[j]}{t}{c}) % 10)\n'
@torch.inference_mode()
def run():
    data={'anchors':np.array(anchors)}
    for bits in itertools.product((0,1),repeat=4):
        rows=anchors+queries
        inputs=tok([text(bits,r) for r in rows],add_special_tokens=False)['input_ids']
        lengths=set(map(len,inputs))
        out=torch.empty((len(rows),896))
        assert len(set(map(tuple,inputs)))==332
        for n in sorted(lengths):
            indices=[i for i,x in enumerate(inputs) if len(x)==n]
            for a in range(0,len(indices),64):
                ix=indices[a:a+64]
                h.clear()
                try:m.model(input_ids=torch.tensor([inputs[i] for i in ix]),use_cache=False)
                except End:pass
                out[ix]=h[0]
        key=''.join(map(str,bits))
        data[key]=out.numpy()
        print(key,sorted(lengths))
    np.savez_compressed('formats.npz',**data)
run()
