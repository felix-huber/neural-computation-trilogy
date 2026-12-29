import math,sys

def read(blob):
    if len(blob)!=44:
        raise ValueError("record length")
    bits=int.from_bytes(blob,"little")
    laws=[(bits>>(2*k))&3 for k in range(7)]
    rank=bits>>14
    if rank>=math.factorial(70):
        raise ValueError("record range")
    pool=list(range(70))
    table=[]
    for i in range(69,-1,-1):
        a,rank=divmod(rank,math.factorial(i))
        table.append(pool.pop(a))
    return table,laws

def feed(s,k,d,laws):
    a=s[k]
    if a<0 or laws[k]==1:
        s[k]=d
    elif laws[k]==2:
        s[k]=min(a,d)
    elif laws[k]==3:
        s[k]=max(a,d)

def run(compiled,trace):
    table,laws=compiled
    stack=[[-1]*7]
    observed=[]
    for token in trace:
        if token<70:
            k,d=divmod(table[token],10)
            if len(stack)==1:
                stack[0][k]=d
            else:
                feed(stack[-1],k,d,laws)
        elif token==70:
            stack.append([-1]*7)
        elif token==71 or token==72:
            frame=stack.pop()
            if token==72:
                for k,v in enumerate(frame):
                    if v>=0:
                        if len(stack)==1:
                            stack[0][k]=v
                        else:
                            feed(stack[-1],k,v,laws)
        elif token==73:
            view=[-1]*7
            for layer in stack[1:]:
                for k,v in enumerate(layer):
                    if v>=0:
                        feed(view,k,v,laws)
            observed.extend(v if v>=0 else b if b>=0 else 10 for b,v in zip(stack[0],view))
        else:
            raise ValueError("token range")
    if len(stack)!=1:
        raise ValueError("open frame")
    return bytes(observed)

def pairs(compiled,packet):
    table,laws=compiled
    base=[-1]*7
    delta=[-1]*7
    for i,v in enumerate(packet):
        k,d=divmod(table[v],10)
        if i<7:
            base[k]=d
        else:
            feed(delta,k,d,laws)
    before=bytes(base)
    for k,v in enumerate(delta):
        if v>=0:
            base[k]=v
    return before+bytes(base)

if __name__=="__main__":
    from pathlib import Path
    compiled=read(Path(sys.argv[1]).read_bytes())
    for line in sys.stdin:
        print(list(run(compiled,bytes.fromhex(line.strip()))))
