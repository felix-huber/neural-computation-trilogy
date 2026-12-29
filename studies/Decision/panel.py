from collections import defaultdict, Counter
import json, random, sys
import pyarrow as pa
from tokenizers import Tokenizer
from pathlib import Path
assert __debug__
tok=Tokenizer.from_file(sys.argv[1])
rows=pa.ipc.open_stream(pa.memory_map(sys.argv[2])).read_all().to_pylist()
by=defaultdict(list)
for row in rows:
    by[row["category"]].append(row)
r=random.Random(42)
panel=[]
for j,cat in enumerate(sorted(by)):
    pool=list(by[cat])
    r.shuffle(pool)
    panel.extend(pool[:5000//len(by)+(j<5000%len(by))])
assert len(panel)==len(set(x["question_id"] for x in panel))==5000
instr="Answer the following multiple-choice question. Output ONLY the single capital letter A, B, C, D, E, F, G, H, I, or J."
ns=Counter()
lost=0
truncated=0
long=0
for row in panel:
    options=row["options"][:10]
    ns[len(options)]+=1
    front="<|turn>user\n"+instr+"\n\nQuestion: "+row["question"].strip()
    tail="".join(f"\n{chr(65+i)}. {opt}" for i,opt in enumerate(options))
    full=front+tail+"\nAnswer:<turn|>\n<|turn>model\n"
    length=len(tok.encode(full,add_special_tokens=False).ids)
    truncated+=length>420
    long+=length>1024
    lost+=len(tok.encode(front,add_special_tokens=False).ids)>=420
print(json.dumps(dict(options=ns,random_pct=sum(v/k for k,v in ns.items())/50,over420=truncated,front420=lost,over1024=long)))
assert (ns[10],truncated,lost,long)==(4057,445,42,8)
