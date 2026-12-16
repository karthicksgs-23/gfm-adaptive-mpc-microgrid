"""All experiments of the extended study. Finished rows are skipped, so an interrupted run can be resumed.
A scenarios S1-S6 x 10 seeds x 7 controllers | B 300 random microgrids x 7 controllers
C sweeps: control delay, measurement noise, PV fluctuation | D ablations of MM-AMPC on random cases 0-99"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import csv, json, pickle, sys
import numpy as np
from multiprocessing import Pool
from gfm_sim import *
from mm_ampc import MMAMPC
R = "../results_v4/"
TH = json.load(open("../results/arx_nominal.json"))["theta"]
CTRL = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC", "DO-MPC", "MM-AMPC"]
ABL = {"MM no-weight-rule": dict(sched=1.0), "MM no-dither": dict(dither=0.0)}
LS = ("load", 0.2)
SCEN = {"S1": ({}, dict(T=16, events=[(10.0, *LS)]), [10.0]),
        "S2": (dict(H=1.5, D=0.6, Ssg=0.3), dict(T=16, events=[(10.0, *LS)]), [10.0]),
        "S3": (dict(Xf=0.35, Xs=0.6), dict(T=16, events=[(10.0, *LS)]), [10.0]),
        "S4": (dict(H=2.0, Ssg=0.45, pv_sigma=0.025), dict(T=16, events=[(10.0, "pvdip", (0.3, 1.0))]), [10.0]),
        "S5": ({}, dict(T=26, events=[(8.0, "trip", (1.5, 0.3, 0.08)), (18.0, *LS)]), [8.0, 18.0]),
        "S6": (dict(H=1.5, D=0.6, Ssg=0.3, Xf=0.35, Xs=0.6, pv_sigma=0.025), dict(T=16, events=[(10.0, *LS)]), [10.0])}
def make(n, seed):
    if n == "Droop": return Droop()
    if n == "VSG": return VSG()
    if n == "MPC": return MPC(TH)
    if n in ("AMPC", "AMPC-NS"): return AMPC(TH, supervised=n == "AMPC", seed=seed)
    if n == "DO-MPC": return MMAMPC(adaptive=False)
    return MMAMPC(seed=seed, **ABL.get(n, {}))
class Delay:
    """Holds the controller output back by n control periods (communication or computation delay)."""
    def __init__(s, c, n): s.c, s.q, s.tauJ = c, [(0.1, 1.0)] * n, getattr(c, "tauJ", 0.0)
    def step(s, m): s.q.append(s.c.step(m)); return s.q.pop(0)
def mc_params(i):
    r = np.random.default_rng(5000 + i if i < 100 else 20000 + i)      # cases 0-99 as in the first study
    return dict(NOMINAL, H=r.uniform(1, 5), D=r.uniform(0.5, 1.5), Ssg=r.uniform(0.25, 0.6), R=r.uniform(0.04, 0.06),
                Tg=r.uniform(0.2, 0.5), Tt=r.uniform(0.3, 1.0), Xf=r.uniform(0.1, 0.35), Xs=r.uniform(0.2, 0.7)), r.uniform(0.1, 0.25)
def run(job):
    study, case, name, seed, opt = job
    tevs = [10.0]; sc = None
    if study == "A": mod, sc, tevs = SCEN[case]; prm = dict(NOMINAL, **mod)
    else:
        prm, st = mc_params(int(case)); sc = dict(T=16, events=[(10.0, "load", st)])
        k, v = opt
        if k == "noise": prm["f_noise"] *= v; prm["p_noise"] *= v
        if k == "pv": prm["pv_sigma"] = v
    c = make(name, seed); cc = Delay(c, int(opt[1])) if opt[0] == "delay" and opt[1] else c
    log = simulate(cc, prm, sc, seed); out = []
    hh = getattr(c, "H_hat", None)
    for e, te in enumerate(tevs):
        m = metrics(log, te, 0.1, window=min(6.0, sc["T"] - te))
        Ht = prm["H"] if not (case == "S5" and e == 1) else 1.5
        a, b = int((te - 4) / TS), int(te / TS)
        h = float(np.mean(hh[a:b])) if hh else np.nan
        out.append([study, case, name, seed, opt[0], opt[1], e + 1, Ht, prm["Ssg"], *[m[k] for k in MET], h])
    if study == "A" and seed == 1:
        pickle.dump(dict(log=log, H_hat=hh, d_hat=getattr(c, "d_hat", None)), open(f"{R}trace_{case}_{name}.pkl", "wb"))
    return out
MET = ["nadir_Hz", "rocof_Hz_s", "settle_s", "iae_Hz_s", "dV_max_pu", "P_peak_pu", "dP_end_pu", "effort", "unstable"]
HEAD = ["study", "case", "controller", "seed", "opt", "val", "event", "H", "Ssg", *MET, "H_hat"]
if __name__ == "__main__":
    J = [("A", s, c, sd, ("-", 0)) for s in SCEN for c in CTRL for sd in range(1, 11)]
    J += [("B", str(i), c, 7000 + i, ("-", 0)) for i in range(300) for c in CTRL]
    J += [("D", str(i), c, 7000 + i, ("-", 0)) for i in range(100) for c in ABL]
    sw = [("delay", v) for v in (0, 1, 2, 3)] + [("noise", v) for v in (3, 10)] + [("pv", v) for v in (0.005, 0.03, 0.045)]
    J += [("C", str(i), c, 7000 + i, o) for o in sw for i in range(30) for c in ("Droop", "MPC", "AMPC", "DO-MPC", "MM-AMPC")]
    f = R + "runs.csv"; done = set()
    if os.path.exists(f):
        for r in csv.DictReader(open(f)): done.add((r["study"], r["case"], r["controller"], r["seed"], r["opt"], r["val"]))
    else: csv.writer(open(f, "w", newline="")).writerow(HEAD)
    J = [j for j in J if (j[0], j[1], j[2], str(j[3]), j[4][0], str(j[4][1])) not in done]
    print(len(J), "runs to do", flush=True)
    with Pool(6, maxtasksperchild=200) as p, open(f, "a", newline="") as g:
        w = csv.writer(g)
        for n, o in enumerate(p.imap_unordered(run, J, chunksize=2)):
            w.writerows(o); g.flush()
            if n % 200 == 0: print(n, flush=True)
    print("ALL DONE")
