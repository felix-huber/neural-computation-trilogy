"""Independent check of recorded outcomes and the supplied solution keys."""
import json,collections,math
from pathlib import Path
from fractions import Fraction as Q
assert __debug__
read=lambda path:json.loads(Path(path+'.json').read_text())
raw=list(map(json.loads,Path('trials.jsonl').read_text().splitlines()))
assert len(raw)==200 and {(r['law'],r['run']) for r in raw}=={(i,j) for i in range(10) for j in range(20)}
report=read('results')
names=[r.split('|')[1:] for r in Path('vocabulary.txt').read_text().splitlines()]
nameidx={v:i for i,row in enumerate(names) for v in row}
assert len(nameidx)==150
def value(v,u):
    return Q(v)*{'cm':Q(1,100),'cm/s':Q(1,100),'cm/s2':Q(1,100),'%':Q(1,100),
        'ms':Q(1,1000),'g':Q(1,1000),'g*m/s':Q(1,1000),'cm2':Q(1,10000),
        'L':Q(1,1000),'kHz':1000}.get(u,1)
def check(item,law):
    state={}
    for s in item['text'][:-1].split('. '):
        if s.startswith('Log '):continue
        if s.startswith('Find '):
            goal,u=s[5:].rsplit(' in ',1)
            continue
        if s=='Undo correction':
            state=before
            continue
        if s.startswith('Withdraw '):
            del state[s[9:]]
            continue
        if ' measures ' in s:v,n=s.split(' measures ')
        elif s.startswith('Correct '):
            before=state.copy()
            n,v=s[8:].split(' to ')
        else:n,v=s[6:].split(' is ')
        state[n]=value(*v.split())
    assert goal not in state
    state[goal]=value(item['answer'],u)
    assert sorted(nameidx[n] for n in state)==list(range(3*law,3*law+3))
    x,y,z=[state[n] for n in sorted(state,key=nameidx.get)]
    assert min(x,y,z)>0 and [z==2*x+2*y,z*y==x,z==x*y,z*(x+y)==2*x*y,
        (z+1)*y==x,z==x*x*y,2*z*y==x*x,y+z==x,z==x*(x+4*y),4*z*y==x][law]
    return nameidx[goal]%3
assert len(Path('operators.bin').read_bytes())==30
metrics={tag:[0]*6 for tag in report['scores']}
goals=collections.Counter()
utterances=set()
for r in raw:
    assert len(r['items'])==50
    ok=set(metrics)
    for it in r['items']:
        a=it['answer']
        assert (a is None)==(it['block']==4)
        if a is not None:goals[check(it,r['law'])]+=1
        utterances.add(it['text'])
        for tag,stats in metrics.items():
            b=it['output'].get(tag)
            if a is None:k=3+int(b is not None)
            elif b is None:k=2
            elif Q(a)==Q(b):k=0
            else:k=1
            if k not in (0,3):ok.discard(tag)
            stats[k]+=1
    for tag in ok:metrics[tag][5]+=1
assert metrics==report['scores'] and goals=={2:4000,0:2000,1:2000}
anon=[q['answer'] for r in raw for i in (0,1) for q in r['items'] if q['block'] in (i,i+2)]
assert anon==read('anonymous')
lens=report['controls']['lens']
for r in lens:
    for k in ('original','original_named','inverse_named'):assert math.isclose(r[k],r['reference'])
    assert math.isclose(-r['inverse'],r['reference'])
assert len(lens)==50
assert all(t[-1][-1]==1 for _,t in report['trace'])
assert read('certificate')['pair_counts']==[68112]*6
assert read('universal')['best']==[39,32]
neural=read('neural')
assert len(neural['scores'])==88
correct=sum(max(scores[0],key=lambda k:sum(q[k] for q in scores))==names[nameidx[alias]][0] for alias,scores in neural['scores'].items())
print(dict(trials=len(raw),unique_text=len(utterances),goals=dict(goals),qwen_role_top1=correct,alias_cases=len(neural['scores']),lens_flips=len(lens),anonymous=len(anon)))
print(metrics)
