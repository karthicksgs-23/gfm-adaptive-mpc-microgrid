"""Cycle time of each controller, one process, nothing else running."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import time, json, numpy as np
from run_v4 import *
o={}
for n in ["MPC","AMPC","DO-MPC","MM-AMPC"]:
    c=make(n,1); f=c.step; T=[]
    def st(m): 
        t=time.perf_counter(); r=f(m); T.append(1e3*(time.perf_counter()-t)); return r
    c.step=st; simulate(c,NOMINAL,dict(T=16,events=[(10.,"load",.2)]),1); T=T[20:]
    o[n]=dict(mean=float(np.mean(T)),p99=float(np.percentile(T,99)),max=float(np.max(T))); print(n,o[n])
json.dump(o,open(R+"timing.json","w"))
