"""Development check on tuning cases only (seeds 201-203, MC cases 900+; none is used in the paper results)."""
import json,sys,numpy as np,pandas as pd
from multiprocessing import Pool
import os; os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0,'.')
from gfm_sim import *
from mm_ampc import MMAMPC
TH=json.load(open('../results/arx_nominal.json'))['theta']
SC={"S1":({},dict(T=16,events=[(10.,"load",.2)])),"S2":(dict(H=1.5,D=.6,Ssg=.3),dict(T=16,events=[(10.,"load",.2)])),
"S4":(dict(H=2.,Ssg=.45,pv_sigma=.025),dict(T=16,events=[(10.,"pvdip",(.3,1.))])),"H5":(dict(H=5.),dict(T=16,events=[(10.,"load",.2)]))}
def run(a):
    s,c,sd=a; mod,sc=SC[s]; prm=dict(NOMINAL,**mod)
    k=MPC(TH) if c=="MPC" else AMPC(TH,seed=sd) if c=="AMPC" else MMAMPC(adaptive=c=="MM",seed=sd)
    L=simulate(k,prm,sc,sd); m=metrics(L,10.,.1)
    hh=np.array(getattr(k,'H_hat',[np.nan])); return dict(s=s,c=c,nadir=abs(m['nadir_Hz']),rocof=m['rocof_Hz_s'],iae=m['iae_Hz_s'],Pk=m['P_peak_pu'],dPe=m['dP_end_pu'],eff=m['effort'],H5_10=np.mean(hh[250:500]) if len(hh)>500 else np.nan)
if __name__=="__main__":
    with Pool(6) as p: r=p.map(run,[(s,c,sd) for s in SC for c in("MPC","AMPC","DO","MM") for sd in(201,202,203)])
    print(pd.DataFrame(r).groupby(['s','c']).mean().round(3).to_string())
