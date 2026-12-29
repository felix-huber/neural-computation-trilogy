"""Verify stored runs. Use --live to regenerate results. Use --lean to check proofs."""
from pathlib import Path
import tempfile,subprocess,sys,json
assert __debug__
def norm(x):
    if isinstance(x,list):return list(map(norm,x))
    if isinstance(x,dict):
        return {k:norm(v) for k,v in x.items() if not k.endswith(('_ms','_us'))}
    return x
def read(name):return json.loads(Path(name+'.json').read_text())
for name in ['learn','cost','audit','repair','stress']:
    data=read(name)
    assert norm(data)==norm(read('studio/'+name)),name
    print(name,'two CPUs agree on non-timing data')
def cpp(text):
    rows=[line.split() for line in text.splitlines()[1:]]
    return {r[0]:list(map(int,r[1:-1])) for r in rows}
decoded=cpp(Path('decode.txt').read_text())
assert decoded==cpp(Path('studio/decode.txt').read_text()) and len(decoded)==7
assert decoded['original30']==[3,17150400,17150400,139482,0]
stress=read('stress')
for k,row in zip(('stress30','naive30','first30','final30'),[stress['original'],stress['naive'],*stress['attempts']],strict=True):
    assert decoded[k]==[row['md'],row['cases'],row['cases']-row['unresolved'],row['reads'],row['unresolved']]
assert decoded['final30']==[3,17150400,17150400,789204,0]
assert stress['original']['indistinguishable']==22
print('C++ full decoding agrees with ambiguity counts for all four stress layouts')
if '--live' in sys.argv:
    assert cpp(subprocess.check_output([sys.executable,'-B','independent.py'],text=True))==decoded
    print('C++ reproduced')
    for name,file in [('learn','learn'),('cost','recover'),('audit','audit'),('repair','repair'),('stress','stress')]:
        out=json.loads(subprocess.check_output([sys.executable,'-B',file+'.py']))
        assert norm(out)==norm(read(name)),name
        print(file,'reproduced')
d=read('studio/learn')
assert len(d['neural'])==120 and len(d['symbolic_folds'])==5
for family in ('onehot','moved-onehot','equality','moved-equality'):
    rows=[r for r in d['neural'] if r['features']==family]
    assert len(set((r['fold'],r['seed']) for r in rows))==30
    print(family,'held-out quartets per seed',*[sum(r['unseen_correct'] for r in rows if r['seed']==s) for s in (101,202,303,404,505)])
print('symbolic held-out',*[sum(r[key] for r in d['symbolic_folds']) for key in ('xor_hits','probe_hits')])
assert d['design']==dict(tried=558,balanced=18,found=[[1,0,5]])
assert d['xor']['n_solutions']==256
for row in read('audit'):
    assert sum(int(k)*v for k,v in row['lists'].items())==row['nrows']
repair=read('repair')
assert repair['edge']==[0,4]
print('repair',[(r['n'],r['before']['unresolved'],r['after']['unresolved']) for r in repair['transfer']])
if '--lean' in sys.argv:
    def lean(path):
        return subprocess.run(['lean','+v4.37.1',str(path)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    file=Path('Probe.lean')
    p=lean(file)
    assert p.returncode==0 and 'sorryAx' not in p.stdout and 'warning:' not in p.stdout
    print(p.stdout.strip())
    with tempfile.TemporaryDirectory() as d:
        for old,new in [('a%2=0','a%2=1'),('= 7)', '= 8)')]:
            bad=Path(d)/'Bad.lean'
            assert file.read_text().count(old)==1
            bad.write_text(file.read_text().replace(old,new))
            out=lean(bad)
            assert out.returncode==1 and 'error:' in out.stdout
            print('rejected mutation',old,new)
