"""Query the 72-byte example without the original writes, weights or other data."""
from pathlib import Path
from codec import Codec,answer
import sys
n=2**20
c=Codec(n,7,10,4)
blob=Path(__file__).with_name('million.bin').read_bytes()
if len(blob)!=(c.bits+7)//8:raise ValueError('wrong length')
e={}
for spec in sys.argv[1:]:
    i,event=spec.split('=')
    i=int(i)
    if i in e or i not in range(n) or len(e)>=4:raise ValueError('invalid position or edit budget')
    e[i]=None if event=='drop' else int(event)
    if e[i] is not None and not 0<=e[i]<70:raise ValueError('invalid event')
print(answer(c.decode(blob),e,10))
