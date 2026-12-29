"""Warm, CPU, restricted digit decision. Run all 1000 triplets and two out-of-contract edits."""
import os,time,json,itertools
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch,transformers,numpy as np
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
t0=time.perf_counter()
rev=json.loads(Path('capture.json').read_text())['revision']
root=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots'/rev
tok=transformers.AutoTokenizer.from_pretrained(root,local_files_only=True)
m=transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float32,attn_implementation='eager').cpu().eval()
m.requires_grad_(False)
assert all(p.device.type=='cpu' and not p.requires_grad for p in m.parameters())
digits=torch.tensor([tok.encode(str(i),add_special_tokens=False)[0] for i in range(10)])
head=m.lm_head.weight[digits].detach()
load=time.perf_counter()-t0
class End(Exception):pass
def first(x):
    out=[]
    def stop(mod,args):
        out.append(args[0][:,-1].clone())
        raise End
    h=m.model.layers[1].register_forward_pre_hook(stop)
    try:
        try:m.model(input_ids=x,use_cache=False,output_attentions=True)
        except End:pass
    finally:h.remove()
    return out[0]
def build(rows,expr):
    prompts=[f'>>> print({i})\n{i}\n>>> print({k})\n{k}\n>>> print('+expr.format(b=j)+')\n' for i,j,k in rows]
    return torch.tensor(tok(prompts,add_special_tokens=False)['input_ids'])
@torch.inference_mode()
def run():
    pool=json.loads(Path('read.json').read_text())['contexts'][:10]
    rows=list(itertools.product(range(10),repeat=3))
    target=torch.tensor([j for i,j,k in rows])
    unseen=torch.tensor([list(r) not in pool for r in rows])
    assert unseen.sum()==990
    x=build(rows,'{b}')
    t=time.perf_counter()
    H=first(build(pool,'{b}')).double()
    mu=H.mean(0)
    W=torch.linalg.pinv(H-mu,rtol=1e-6)@(torch.eye(10,dtype=torch.double)-.1)
    fit=time.perf_counter()-t
    def early(x):return ((first(x).double()-mu)@W).argmax(1)
    def full(x):return (m.model(input_ids=x,use_cache=False,output_attentions=True).last_hidden_state[:,-1]@head.T).argmax(1)
    # Template-specific direct control. Inputs have already been tokenized and validated.
    col=int(torch.nonzero(build([(0,0,0)],'{b}')[0]!=build([(0,1,0)],'{b}')[0]).item())
    def direct(x):return (x[:,col,None]==digits).long().argmax(1)
    methods=dict(early=early,full=full,direct=direct)
    for f in methods.values():f(x[:100])
    timings={k:[] for k in methods}
    pred={}
    for rep in range(3):
        for k in (['full','early','direct'],['early','direct','full'],['direct','full','early'])[rep]:
            now=time.perf_counter()
            y=torch.cat([methods[k](b) for b in x.split(100)])
            timings[k].append(time.perf_counter()-now)
            if k in pred:assert torch.equal(pred[k],y)
            pred[k]=y
    out=dict(load=load,fit=fit,seconds=timings,medians={k:float(np.median(v)) for k,v in timings.items()},
        test={k:int((v[unseen]==target[unseen]).sum()) for k,v in pred.items()},
        correct={k:int((v==target).sum()) for k,v in pred.items()},agreement=int((pred['early']==pred['full']).sum()))
    for name,prompt,gold in [('extra_parentheses','({b})',target),('plus_one','({b}+1)%10',(target+1)%10)]:
        xx=build(rows,prompt)
        z=torch.cat([early(b) for b in xx.split(100)])
        pred[name]=z
        out[name]=dict(correct=int((z==gold).sum()),copied=int((z==target).sum()),length=xx.shape[1])
    print(out)
    Path('exit.json').write_text(json.dumps(out,indent=2))
    np.savez('exit.npz',target=target.numpy(),test=unseen.numpy(),**{k:v.numpy() for k,v in pred.items()})
if __name__=='__main__':run()
