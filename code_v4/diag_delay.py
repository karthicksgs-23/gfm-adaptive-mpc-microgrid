"""Which part of MM-AMPC oscillates with a 40-60 ms control delay? Development microgrids 900-929 plus the two failing cases."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import pandas as pd
from run_v4 import *
def job(a):
    i,av,dl=a; prm,st=mc_params(i) if i<100 else None
def go(a):
    i,av,dl=a
    if i<300: prm,st=mc_params(i)
    else:
        prm,st=mc_params(i)      # seed 20000+i, outside the 300 study cases
    c=MMAMPC(seed=7000+i); c.qv_ctrl.adaptive=av; cc=Delay(c,dl) if dl else c
    m=metrics(simulate(cc,prm,dict(T=16,events=[(10.,"load",st)]),7000+i),10.,.1)
    return dict(i=i,adaptV=av,delay=dl,nadir=abs(m["nadir_Hz"]),effort=m["effort"],dV=m["dV_max_pu"])
if __name__=="__main__":
    with Pool(6) as p: d=pd.DataFrame(p.map(go,[(i,a,dl) for i in [9,27]+list(range(900,930)) for a in (True,False) for dl in (0,2,3)]))
    print(d[d.i<100].round(4).to_string()); print(d[d.i>=900].groupby(["delay","adaptV"]).agg(nadir=("nadir","mean"),effmax=("effort","max"),n_osc=("effort",lambda x:(x>3).sum()),dV=("dV","mean"),dVmax=("dV","max")).round(4).to_string())
