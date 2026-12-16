"""Development grid on tuning cases only: random microgrids 900-923 (never used in the paper results)."""
import json,sys,os,itertools; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np,pandas as pd
from multiprocessing import Pool
from gfm_sim import *
from mm_ampc import MMAMPC
TH=json.load(open('../results/arx_nominal.json'))['theta']
def mc(i):
    r=np.random.default_rng(5000+i)
    return dict(NOMINAL,H=r.uniform(1,5),D=r.uniform(.5,1.5),Ssg=r.uniform(.25,.6),R=r.uniform(.04,.06),Tg=r.uniform(.2,.5),Tt=r.uniform(.3,1.),Xf=r.uniform(.1,.35),Xs=r.uniform(.2,.7)),r.uniform(.1,.25)
V={"MPC":None,"AMPC":None,"DO":dict(adaptive=False)}
for q,s,f in [(2.5e-3,1,.995),(2.5e-3,3,.995),(5e-3,3,.995),(1e-3,3,.995),(2.5e-3,3,.999),(2.5e-3,3,.98)]: V[f"MM q{q} s{s} f{f}"]=dict(q_d=q,sched=s,forget=f)
def run(a):
    i,v=a; prm,st=mc(i); k=MPC(TH) if v=="MPC" else AMPC(TH,seed=7000+i) if v=="AMPC" else MMAMPC(seed=7000+i,**V[v])
    L=simulate(k,prm,dict(T=16,events=[(10.,"load",st)]),7000+i); m=metrics(L,10.,.1)
    hh=np.array(getattr(k,'H_hat',[np.nan]*800)); return dict(i=i,v=v,H=prm['H'],nadir=abs(m['nadir_Hz']),rocof=m['rocof_Hz_s'],iae=m['iae_Hz_s'],dPe=m['dP_end_pu'],Herr=abs(np.mean(hh[300:500])-prm['H'])/prm['H'])
if __name__=="__main__":
    with Pool(6) as p: d=pd.DataFrame(p.map(run,[(i,v) for i in range(900,924) for v in V]))
    n=d.pivot(index='i',columns='v',values='nadir'); H=d.drop_duplicates('i').set_index('i').H; r=d.pivot(index='i',columns='v',values='rocof')
    t=d.groupby('v')[['nadir','rocof','iae','dPe','Herr']].mean()
    t['win_MPC']=(n.lt(n.MPC,axis=0)).mean(); t['win_AMPC']=(n.lt(n.AMPC,axis=0)).mean(); t['rocwin_MPC']=r.lt(r.MPC,axis=0).mean()
    g=(n.sub(n.MPC,axis=0)).div(n.MPC,axis=0)*-100
    for lo,hi in((1,2),(2,3.5),(3.5,5)): t[f'gain{lo}-{hi}']=g[(H>=lo)&(H<hi)].mean()
    print(t.round(3).to_string())
