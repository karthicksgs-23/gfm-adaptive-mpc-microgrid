"""Scenario study (S1-S5, 10 seeds each) and Monte Carlo study (100 random microgrids)."""
import json, pickle, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.stats import wilcoxon
from gfm_sim import *

TH = json.load(open("../results/arx_nominal.json"))["theta"]
CTRL = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC"]


def make(name, seed):
    if name == "Droop": return Droop()
    if name == "VSG": return VSG()
    if name == "MPC": return MPC(TH)
    if name == "AMPC-NS": return AMPC(TH, supervised=False, seed=seed)
    return AMPC(TH, supervised=True, seed=seed)


SCEN = {
    "S1 Nominal": (dict(), dict(T=16, events=[(10.0, "load", 0.2)]), [10.0]),
    "S2 Low inertia": (dict(H=1.5, D=0.6, Ssg=0.3), dict(T=16, events=[(10.0, "load", 0.2)]), [10.0]),
    "S3 Weak coupling": (dict(Xf=0.35, Xs=0.6), dict(T=16, events=[(10.0, "load", 0.2)]), [10.0]),
    "S4 PV cloud": (dict(H=2.0, Ssg=0.45, pv_sigma=0.025), dict(T=16, events=[(10.0, "pvdip", (0.3, 1.0))]), [10.0]),
    "S5 Genset trip": (dict(), dict(T=26, events=[(8.0, "trip", (1.5, 0.3, 0.08)), (18.0, "load", 0.2)]), [8.0, 18.0]),
}


def run_scen(args):
    sname, cname, seed = args
    mod, sc, tevs = SCEN[sname]
    prm = dict(NOMINAL, **mod)
    c = make(cname, seed)
    log = simulate(c, prm, sc, seed)
    rows = []
    for i, te in enumerate(tevs):
        m = metrics(log, te, prm["P0"], window=min(6.0, sc["T"] - te))
        rows.append(dict(scenario=sname, event=i + 1, controller=cname, seed=seed, **m,
                         solve_ms=1e3 * np.mean(c.solve_times) if hasattr(c, "solve_times") else np.nan,
                         solve_ms_p99=1e3 * np.percentile(c.solve_times, 99) if hasattr(c, "solve_times") else np.nan))
    keep = None
    if seed == 1:
        keep = dict(log=log, H_hat=list(getattr(c, "H_hat", [])), theta=np.array(getattr(c, "theta_log", [])),
                    events=getattr(c, "events", 0), rejects=getattr(c, "rejects", 0))
    return rows, (sname, cname, keep)


def mc_params(i):
    r = np.random.default_rng(5000 + i)
    return dict(NOMINAL, H=r.uniform(1, 5), D=r.uniform(0.5, 1.5), Ssg=r.uniform(0.25, 0.6),
                R=r.uniform(0.04, 0.06), Tg=r.uniform(0.2, 0.5), Tt=r.uniform(0.3, 1.0),
                Xf=r.uniform(0.1, 0.35), Xs=r.uniform(0.2, 0.7)), r.uniform(0.1, 0.25)


def run_mc(args):
    i, cname = args
    prm, step = mc_params(i)
    c = make(cname, 7000 + i)
    log = simulate(c, prm, dict(T=16, events=[(10.0, "load", step)]), 7000 + i)
    m = metrics(log, 10.0, prm["P0"])
    return dict(case=i, controller=cname, H=prm["H"], Ssg=prm["Ssg"], Xf=prm["Xf"], step=step, **m)


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(s, c, sd) for s in SCEN for c in CTRL for sd in range(1, 11)]
    with Pool(8) as pool:
        out = pool.map(run_scen, jobs, chunksize=2)
        rows = [r for o in out for r in o[0]]
        traces = {(o[1][0], o[1][1]): o[1][2] for o in out if o[1][2] is not None}
        print("scenarios done", round(time.time() - t0), "s")
        mc = pool.map(run_mc, [(i, c) for i in range(100) for c in CTRL], chunksize=4)
    print("MC done", round(time.time() - t0), "s")
    df = pd.DataFrame(rows)
    df.to_csv("../results/scenario_runs.csv", index=False)
    pd.DataFrame(mc).to_csv("../results/montecarlo_runs.csv", index=False)
    pickle.dump(traces, open("../results/traces_seed1.pkl", "wb"))
