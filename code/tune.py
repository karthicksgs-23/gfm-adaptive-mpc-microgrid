"""Fair tuning at the nominal point only (S1 load step, seeds 101-103).
VSG: virtual inertia Hv. MPC: weights (q_r scale, r_s, r_d). AMPC inherits the MPC weights."""
import json, itertools
import numpy as np
from multiprocessing import Pool
from gfm_sim import *

arx = json.load(open("../results/arx_nominal.json"))
TH = arx["theta"]
SC = dict(T=16, events=[(10.0, "load", 0.2)])
SEEDS = [101, 102, 103]


def run(args):
    kind, par = args
    out = []
    for sd in SEEDS:
        if kind == "VSG":
            c = VSG(Hv=par)
        else:
            qr, rs, rd = par
            c = MPC(TH, q_r=qr / 0.01 ** 2, r_s=1 / rs ** 2, r_d=1 / rd ** 2)
        m = metrics(simulate(c, NOMINAL, SC, sd), 10.0, NOMINAL["P0"])
        out.append(m)
    return kind, par, {k: float(np.mean([o[k] for o in out])) for k in out[0]}


if __name__ == "__main__":
    jobs = [("VSG", h) for h in [0.1, 0.25, 0.5, 1.0, 2.0]]
    jobs += [("MPC", p) for p in itertools.product([0.01, 0.05, 0.2], [0.03, 0.06, 0.12], [0.04, 0.08, 0.16])]
    with Pool(8) as pool:
        res = pool.map(run, jobs)
    droop = [metrics(simulate(Droop(), NOMINAL, SC, sd), 10.0, NOMINAL["P0"]) for sd in SEEDS]
    dP_droop = np.mean([d["dP_end_pu"] for d in droop])
    print("droop IAE", np.mean([d["iae_Hz_s"] for d in droop]), "dP_end", dP_droop)
    rows = []
    for kind, par, m in res:
        ok = abs(m["dP_end_pu"] - dP_droop) <= 0.02 and m["P_peak_pu"] <= 0.5
        rows.append(dict(kind=kind, par=str(par), ok=ok, **m))
        print(kind, par, "ok" if ok else "--", " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    best = {}
    for kind in ["VSG", "MPC"]:
        cand = [r for r in rows if r["kind"] == kind and r["ok"]]
        b = min(cand, key=lambda r: r["iae_Hz_s"])
        best[kind] = b
        print("BEST", kind, b["par"], b["iae_Hz_s"])
    import pandas as pd
    pd.DataFrame(rows).to_csv("../results/tuning_nominal.csv", index=False)
    json.dump({k: v["par"] for k, v in best.items()}, open("../results/tuning_best.json", "w"))
