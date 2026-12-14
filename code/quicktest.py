import json, sys, time
import numpy as np
from gfm_sim import *

arx = json.load(open("../results/arx_nominal.json"))
th = arx["theta"]
A, _ = arx_ss(th)
print("ARX poles", np.round(np.abs(np.linalg.eigvals(A[1:4, 1:4])), 3))


def make(name, seed=0):
    return dict(Droop=lambda: Droop(), VSG=lambda: VSG(), MPC=lambda: MPC(th),
                AMPC0=lambda: AMPC(th, supervised=False, seed=seed),
                AMPC=lambda: AMPC(th, supervised=True, seed=seed))[name]()


which = sys.argv[1] if len(sys.argv) > 1 else "S1"
SC = {
    "S1": (dict(), dict(T=16, events=[(10.0, "load", 0.2)]), 10.0),
    "S2": (dict(H=1.5, D=0.6, Ssg=0.3), dict(T=16, events=[(10.0, "load", 0.2)]), 10.0),
    "S3": (dict(Xf=0.35, Xs=0.6), dict(T=16, events=[(10.0, "load", 0.2)]), 10.0),
}
mod, scen, tev = SC[which]
prm = dict(NOMINAL, **mod)
for nm in ["Droop", "VSG", "MPC", "AMPC0", "AMPC"]:
    c = make(nm)
    t0 = time.time()
    log = simulate(c, prm, scen, seed=1)
    m = metrics(log, tev, prm["P0"])
    extra = ""
    if hasattr(c, "H_hat") and c.H_hat:
        extra = f" Hhat_end={c.H_hat[-1]:.2f} events={c.events} rejects={c.rejects} "
    if hasattr(c, "solve_times"):
        extra += f" solve_ms={1e3*np.mean(c.solve_times):.2f}"
    print(f"{nm:6s} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()) + extra + f" ({time.time()-t0:.1f}s)")
