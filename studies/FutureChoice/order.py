"""Exhaust all nonzero four-edit scalar Boolean discrepancy tables over GF(2)."""
from collections import Counter
import json
from pathlib import Path
assert __debug__
def rank(rows):
    pivots={}
    for x in rows:
        while x:
            p=x.bit_length()-1
            if p not in pivots:
                pivots[p]=x
                break
            x^=pivots[p]
    return len(pivots)
def assess(table,n):
    r=1
    mask=loss=0
    for i in range(1,n+1):
        m=1<<(n-i)
        rows=[(table>>(m*j))&((1<<m)-1) for j in range(1<<i)]
        now,ordinary=rank(rows),rank(rows[::2])
        assert r>=ordinary and now>=ordinary
        loss+=r-ordinary
        if now>ordinary:mask|=m
        r=now
    assert r==1
    bad=[i for i in range(1<<n) if (table>>i)&1]
    witnesses=[i for i in bad if not i&~mask]
    assert witnesses
    order=min(x.bit_count() for x in bad)
    assert order<=mask.bit_count()<=loss
    return order,mask.bit_count(),loss
if __name__=="__main__":
    stats=Counter(assess(t,4) for t in range(1,1<<16))
    total=sum(stats.values())
    tight=sum(c for (o,b,l),c in stats.items() if o==l)
    positive=sum(c for (o,b,l),c in stats.items() if 0<o==l)
    assert total==65535 and assess(1<<15,4)==(4,4,4)
    out=dict(checked=total,tight=tight,positive_tight=positive,
        counts=[[o,b,l,c] for (o,b,l),c in sorted(stats.items())])
    print(total,tight,positive)
    Path("order.json").write_text(json.dumps(out,indent=2)+"\n")

