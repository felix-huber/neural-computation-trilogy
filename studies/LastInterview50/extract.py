import json,sys
import numpy as np
from scipy.optimize import linear_sum_assignment

def extract(pairs):
    counts=np.zeros((70,70),dtype=np.int32)
    for symbols,digits in pairs:
        assert len(symbols)==len(digits)==7
        for sym in symbols:
            for k,d in enumerate(digits):
                counts[sym,10*k+d]+=1
    return linear_sum_assignment(-counts)[1].tolist()

if __name__=="__main__":
    json.dump([extract(packet) for packet in json.load(sys.stdin)],sys.stdout)
