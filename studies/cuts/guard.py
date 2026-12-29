import statistics
from block import *
assert __debug__
tr,val=corpus()
@torch.no_grad()
def run(seed):
    m=Model().eval()
    m.load_state_dict(torch.load('block%d.pt'%seed,map_location='cpu',weights_only=True))
    start=time.perf_counter()
    for b in m.blocks:
        b.origin=b.values.mean(0)
        b.linear=b.keys.T@(b.values-b.origin)/8
    build=time.perf_counter()-start
    def predict(x,p):
        return torch.cat([m(b[:,:-1],page=p) for b in x.split(16)])
    small=tr[:512]
    radius=float((predict(small,-3)-predict(small,8)).abs().max())
    timing={8:[],-3:[]}
    scores={}
    for turn in range(6):
        for p in ([8,-3] if turn%2==0 else [-3,8]):
            begin=time.perf_counter()
            scores[p]=predict(val,p)
            timing[p].append(time.perf_counter()-begin)
    z=scores[-3]
    assert torch.equal(z,predict(val,-2))
    q=z.topk(2).values
    safe=(q[:,:,0]-q[:,:,1])>2*radius
    wrong=z.argmax(2)!=scores[8].argmax(2)
    full_radius=float(abs(z-scores[8]).max())
    assert not (wrong&((q[:,:,0]-q[:,:,1])>2*full_radius)).any()
    windows=(~safe).any(1)
    start=time.perf_counter()
    def guarded():
        result=predict(val,-3)
        pair=result.topk(2).values
        rerun=(pair[:,:,0]-pair[:,:,1]<=2*radius).any(1)
        if rerun.any():result[rerun]=predict(val[rerun],8)
        return result.argmax(2)
    trials=[]
    for _ in range(5):
        start=time.perf_counter()
        decisions=guarded()
        trials.append(time.perf_counter()-start)
    return dict(setup=build,radius_train=radius,radius_test=full_radius,ambiguous=int((~safe).sum()),fallback_windows=int(windows.sum()),
        errors=int(wrong.sum()),missed=int((wrong&safe).sum()),final_flips=int((decisions!=scores[8].argmax(2)).sum()),
        median_native=statistics.median(timing[8]),median_affine=statistics.median(timing[-3]),median_guard=statistics.median(trials),raw=[timing,trials])
out={s:run(s) for s in [42,43,44]}
print([{k:v for k,v in row.items() if k!='raw'} for row in out.values()])
Path('guard.json').write_text(json.dumps(out,indent=2))

