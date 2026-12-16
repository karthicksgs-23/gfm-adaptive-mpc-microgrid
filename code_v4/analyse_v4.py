"""Statistics of the extended study -> results_v4/stats.json and printed tables."""
import json, pickle, numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
R = "../results_v4/"; C = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC", "DO-MPC", "MM-AMPC"]
d = pd.read_csv(R + "runs.csv"); d["nadir"] = d.nadir_Hz.abs()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
out = {}
A, B, Cc, D = (d[d.study == s] for s in "ABCD")
print("rows", len(d), "dups", d.duplicated(["study", "case", "controller", "seed", "opt", "val", "event"]).sum(), "unstable", d.groupby("controller").unstable.sum().to_dict())
print("sizes", A.groupby(["case", "event", "controller"]).size().unique(), B.groupby("controller").size().unique(), D.groupby("controller").size().unique(), Cc.groupby(["opt", "val", "controller"]).size().unique())
M = ["nadir", "rocof_Hz_s", "iae_Hz_s", "settle_s", "P_peak_pu", "dP_end_pu", "dV_max_pu", "effort", "H_hat"]
t = A.groupby(["case", "event", "controller"])[M].agg(["mean", "std"])
print(A.groupby(["case", "event", "controller"])[M].mean().round(4).to_string())
out["A"] = {f"{s}|{e}|{c}": {m: [float(t.loc[(s, e, c), (m, "mean")]), float(t.loc[(s, e, c), (m, "std")])] for m in M} for s, e, c in t.index}
def cmp(x, y):
    """x better (smaller) than y: win share, median relative reduction with bootstrap 95% CI, Wilcoxon p."""
    r = ((y - x) / y * 100).values; rng = np.random.default_rng(0)
    b = np.median(rng.choice(r, (5000, len(r))), axis=1)
    return dict(n=len(r), win=float((r > 0).mean() * 100), med=float(np.median(r)), mean=float(r.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), p=float(wilcoxon(x, y).pvalue))
print("\nscenario paired tests (10 seeds)"); out["Ap"] = {}
for (s, e), g in A.groupby(["case", "event"]):
    for m in ["nadir", "rocof_Hz_s"]:
        p = g.pivot(index="seed", columns="controller", values=m)
        for a, b in [("MM-AMPC", "MPC"), ("MM-AMPC", "AMPC"), ("AMPC", "MPC"), ("DO-MPC", "MPC"), ("MM-AMPC", "DO-MPC")]:
            o = cmp(p[a], p[b]); out["Ap"][f"{s}|{e}|{m}|{a}|{b}"] = o; print(s, e, m, a, "vs", b, f"win {o['win']:.0f} mean {o['mean']:.1f}% p {o['p']:.3g}")
print("\nMONTE CARLO n=300"); print(B.groupby("controller")[M].agg(["mean", "std"]).reindex(C).round(4).T.to_string())
out["B"] = {c: {m: [float(B[B.controller == c][m].mean()), float(B[B.controller == c][m].std())] for m in M} | dict(limit=int((B[B.controller == c].P_peak_pu > 0.549).sum())) for c in C}
piv = {m: B.assign(case=B.case.astype(int)).pivot(index="case", columns="controller", values=m) for m in ["nadir", "rocof_Hz_s", "iae_Hz_s"]}
H = B[B.controller == "MPC"].assign(case=lambda x: x.case.astype(int)).set_index("case").H.sort_index()
PAIRS = [(a, b) for a in ("MM-AMPC", "AMPC", "DO-MPC") for b in C if a != b]
out["Bp"] = {}
for m in piv:
    raw = {(a, b): cmp(piv[m][a], piv[m][b]) for a, b in PAIRS}
    o = sorted(raw, key=lambda k: raw[k]["p"]); run = 0
    for i, k in enumerate(o): run = max(run, min(1, raw[k]["p"] * (len(o) - i))); raw[k]["p_holm"] = run
    for k, v in raw.items(): out["Bp"][f"{m}|{k[0]}|{k[1]}"] = v; print(f"{m:11s} {k[0]:8s} vs {k[1]:8s} win {v['win']:.0f}% med {v['med']:.1f} [{v['lo']:.1f},{v['hi']:.1f}] pHolm {v['p_holm']:.2g}")
print("\nby inertia band"); out["band"] = {}
for lo, hi in [(1, 2), (2, 3.5), (3.5, 5)]:
    i = H[(H >= lo) & (H < hi)].index
    for a, b in [("MM-AMPC", "MPC"), ("AMPC", "MPC"), ("DO-MPC", "MPC"), ("MM-AMPC", "AMPC"), ("MM-AMPC", "DO-MPC")]:
        for m in ["nadir", "rocof_Hz_s"]:
            o = cmp(piv[m].loc[i, a], piv[m].loc[i, b]); out["band"][f"{lo}-{hi}|{m}|{a}|{b}"] = o; print(lo, hi, m, a, b, {k: round(v, 4) for k, v in o.items()})
out["Hest"] = {}
for c in ["AMPC", "MM-AMPC"]:
    g = B[B.controller == c]; e = (g.H_hat - g.H) / g.H * 100
    out["Hest"][c] = dict(mape=float(e.abs().mean()), bias=float(e.mean()), rho=float(spearmanr(g.H_hat, g.H)[0]), medabs=float(e.abs().median()))
print(out["Hest"])
print("\nABLATION (100 cases)"); out["D"] = {}
full = B[(B.controller == "MM-AMPC") & (B.case.astype(int) < 100)]
for c in D.controller.unique():
    g = D[D.controller == c]
    for m in ["nadir", "rocof_Hz_s", "effort"]:
        x = full.assign(case=full.case.astype(int)).set_index("case")[m].sort_index(); y = g.assign(case=g.case.astype(int)).set_index("case")[m].sort_index()
        out["D"][f"{c}|{m}"] = cmp(x, y) | dict(full=float(x.mean()), abl=float(y.mean())); print(c, m, {k: round(v, 4) for k, v in out["D"][f"{c}|{m}"].items()})
    e = (g.H_hat - g.H).abs() / g.H * 100; out["D"][f"{c}|mape"] = float(e.mean()); print(c, "mape", e.mean(), "full", ((full.H_hat - full.H).abs() / full.H * 100).mean())
print("\nSWEEPS (cases 0-29)"); base = B[(B.case.astype(int) < 30)].copy(); out["C"] = {}
for opt, v0 in [("delay", 0), ("noise", 1), ("pv", 0.015)]:
    s = pd.concat([Cc[Cc.opt == opt], base.assign(opt=opt, val=v0)] if opt != "delay" else [Cc[Cc.opt == opt]])
    q = s.groupby(["val", "controller"]).agg(nadir=("nadir", "mean"), rocof=("rocof_Hz_s", "mean"), iae=("iae_Hz_s", "mean"), unstable=("unstable", "sum")).loc[lambda x: x.index.get_level_values(1).isin(["Droop", "MPC", "AMPC", "DO-MPC", "MM-AMPC"])]
    for m in ["nadir", "rocof", "iae", "unstable"]: print(opt, m); print(q[m].unstack().round(4).to_string())
    for v, g in s.groupby("val"):
        p = g.assign(case=g.case.astype(int)).pivot(index="case", columns="controller", values="nadir")
        for a in ["AMPC", "DO-MPC", "MM-AMPC"]: out["C"][f"{opt}|{v:g}|{a}"] = cmp(p[a], p["MPC"])
        for c in ["Droop", "MPC", "AMPC", "DO-MPC", "MM-AMPC"]: out["C"][f"{opt}|{v:g}|{c}|abs"] = [float(p[c].mean()), int(g[g.controller == c].unstable.sum())]
for k, v in out["C"].items():
    if "abs" not in k: print(k, f"win {v['win']:.0f} mean {v['mean']:.1f} p {v['p']:.2g}")
json.dump(out, open(R + "stats.json", "w"), indent=1)
q = d[d.study.isin(["B", "D"])]; q = q[q.case.astype(int) < 100]
json.dump(q.groupby("controller")[["nadir", "rocof_Hz_s", "iae_Hz_s", "effort"]].mean().to_dict("index"), open(R + "ablation_means.json", "w"), indent=1)
