import json,time,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from successor import read,run,pairs

def main():
    assert sys.flags.isolated and sys.flags.no_site
    jobs=json.load(sys.stdin)
    assert sorted(p.name for p in Path.cwd().iterdir())==['reader.py','record.bin','successor.py']
    start=time.perf_counter()
    book,laws=read(Path('record.bin').read_bytes())
    original=book,[1]*7
    custom=book,laws
    decoded=time.perf_counter()-start
    timings=[]
    for _ in range(7):
        start=time.perf_counter()
        answers=[list(pairs(original,p)) for p in jobs["pairs"]]
        timings.append(time.perf_counter()-start)
    def score(compiled):
        return [run(compiled,p).hex() for p in jobs["more"]]
    result=dict(decoded=decoded,run=statistics.median(timings),answers=answers,
                custom=score(custom),assume_last=score(original))
    assert "torch" not in sys.modules and "numpy" not in sys.modules
    json.dump(result,sys.stdout,separators=(',',':'))

main()
