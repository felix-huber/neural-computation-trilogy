"""Streaming candidate recovery. Do not give the selector the hidden row index."""
from world import *
from statistics import median
import json
def parity(w):
    return int(w[0]-w[1])%2
def same(w):
    return int(w[0]==w[1])
def compile_mask(edges):
    def bit(w):
        return sum(w[i]==w[j] for i,j in edges)%2
    return bit
def compile_reader(A,s,write):
    B=[tuple(map(int,f[ids(s,10)])) for f in A]
    pre=[write(w) for w in B]
    tbl=A.tolist()
    def choose(w,t):
        out=[]
        for i,z in enumerate(B):
            if pre[i]==t and sum(v!=u for v,u in zip(z,w))<=2:out.append(i)
        assert out
        if len(out)==1:return None,out[0]
        for j in range(100):
            mapping={tbl[i][j]:i for i in out}
            if len(mapping)==len(out):return j,mapping
        raise AssertionError('no fresh separator')
    return B,choose
def panel():
    errors=[((),())]+[(js,vs) for size in (1,2) for js in combinations(range(7),size) for vs in product(range(1,10),repeat=size)]
    return [(i,pos,v) for i in range(120) for pos,v in errors]
def run():
    doc=json.load(open('learn.json'))
    moved=list(S)
    i,a,b=doc['design']['found'][0];moved[i]=(a,b)
    A=make(10)
    cases=panel()
    rng=np.random.default_rng(1168)
    sample=rng.choice(len(cases),4096,replace=False)
    result={}
    for name,s,write in [('parity',S,parity),('new',moved,same),('xor',S,compile_mask(doc['xor']['edges']))]:
        (B,select),setup=timed(lambda:compile_reader(A,s,write))
        # Time writing on each sampled case separately from the damage generator.
        clean=[B[cases[j][0]] for j in sample]
        def makebits():return [write(w) for w in clean]
        bits=makebits()
        ws=[]
        for j in sample:
            who,pos,v=cases[j]
            w=list(B[who])
            for k,delta in zip(pos,v):w[k]=(w[k]+delta)%10
            ws.append(tuple(w))
        def serve():
            n=0
            for ix,w,t in zip(sample,ws,bits):
                j,out=select(w,t)
                who=cases[ix][0]
                if j is not None:
                    out=out[A[who,j]]
                    n+=1
                assert out==who
            return n
        serve()
        sw=[timed(makebits)[1] for _ in range(9)]
        sr=[timed(serve)[1] for _ in range(5)]
        result[name]=dict(setup_ms=setup,writing_ms=sw,serving_ms=sr,local_cpu_us=(median(sw)+median(sr))*1000/len(sample),
                          n=len(sample),probes=serve())
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
