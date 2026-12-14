import json, numpy as np, pandas as pd
from gfm_sim import *
from run_experiments import SCEN, TH
mod, sc, tev = SCEN["S4 PV cloud"]; prm = dict(NOMINAL, **mod)
class AMPCnoW(AMPC):
    def weights(self): return self.q_f, self.q_r
class AMPCnoFreeze(AMPC):
    def rls(self):
        self.freeze = 0
        return super().rls()
res = {}
for name, mk in [("MPC", lambda s: MPC(TH)), ("AMPC", lambda s: AMPC(TH, seed=s)), ("AMPC no weight schedule", lambda s: AMPCnoW(TH, seed=s)),
                 ("AMPC dither 0", lambda s: AMPC(TH, seed=s, dither=0.0))]:
    out = []
    for s in range(1, 6):
        c = mk(s); L = simulate(c, prm, sc, s); m = metrics(L, 10.0, prm["P0"])
        out.append((abs(m["nadir_Hz"]), m["iae_Hz_s"], getattr(c, "events", 0), c.H_hat[-1] if getattr(c, "H_hat", None) else np.nan,
                    np.mean(c.H_hat[int(5/TS):int(10/TS)]) if getattr(c, "H_hat", None) else np.nan))
    a = np.array(out); res[name] = a.mean(0)
    print(f"{name:26s} nadir={a[:,0].mean():.4f} iae={a[:,1].mean():.3f} events={a[:,2].mean():.1f} Hhat_end={a[:,3].mean():.2f} Hhat_pre={a[:,4].mean():.2f}")
mc = pd.read_csv("../results/montecarlo_runs.csv")
v = mc[mc.controller == "VSG"]
print("VSG MC cases at current limit:", (v.P_peak_pu >= 0.549).sum(), " mean H of those:", v[v.P_peak_pu >= 0.549].H.mean())
