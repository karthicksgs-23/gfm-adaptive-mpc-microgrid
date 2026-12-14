import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
CTRL = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC"]
df = pd.read_csv("../results/scenario_runs.csv"); df["nadir_abs"] = df.nadir_Hz.abs()
ms = lambda s, d=3: f"{s.mean():.{d}f} ± {s.std():.{d}f}"
T3 = []
for (sc, ev) in [("S1 Nominal", 1), ("S2 Low inertia", 1), ("S3 Weak coupling", 1), ("S4 PV cloud", 1), ("S5 Genset trip", 1), ("S5 Genset trip", 2)]:
    g = df[(df.scenario == sc) & (df.event == ev)]
    lab = sc if sc != "S5 Genset trip" else ("S5a Genset trip" if ev == 1 else "S5b Load step after trip")
    for c in CTRL:
        h = g[g.controller == c]
        T3.append([lab, c, ms(h.nadir_abs), ms(h.rocof_Hz_s, 2), ms(h.iae_Hz_s, 2), f"{h.P_peak_pu.mean():.2f}"])
mc = pd.read_csv("../results/montecarlo_runs.csv"); mc["nadir_abs"] = mc.nadir_Hz.abs()
piv = {k: mc.pivot(index="case", columns="controller", values=k) for k in ["nadir_abs", "iae_Hz_s", "rocof_Hz_s"]}
T4 = []
for c in CTRL:
    h = mc[mc.controller == c]
    if c == "AMPC":
        w = p = "–"
    else:
        w = f"{np.mean(piv['nadir_abs'].AMPC < piv['nadir_abs'][c]) * 100:.0f}"
        p = f"{wilcoxon(piv['nadir_abs'].AMPC, piv['nadir_abs'][c]).pvalue:.1e}"
    T4.append([c, ms(h.nadir_abs), ms(h.rocof_Hz_s, 2), ms(h.iae_Hz_s, 2), ms(h.dV_max_pu, 4), f"{h.dP_end_pu.mean():.3f}", w, p])
extra = {c: dict(rocof_win=float(np.mean(piv['rocof_Hz_s'].AMPC < piv['rocof_Hz_s'][c])), rocof_p=float(wilcoxon(piv['rocof_Hz_s'].AMPC, piv['rocof_Hz_s'][c]).pvalue),
                 iae_win=float(np.mean(piv['iae_Hz_s'].AMPC < piv['iae_Hz_s'][c])), iae_p=float(wilcoxon(piv['iae_Hz_s'].AMPC, piv['iae_Hz_s'][c]).pvalue),
                 nadir_red_median=float(np.median((piv['nadir_abs'][c] - piv['nadir_abs'].AMPC) / piv['nadir_abs'][c]) * 100))
         for c in CTRL if c != "AMPC"}
vsg_lim = df[(df.controller == "VSG")].groupby("scenario").P_peak_pu.max().to_dict()
json.dump(dict(T3=T3, T4=T4, extra=extra, vsg_lim=vsg_lim), open("../results/tables.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(extra, indent=1)); print(vsg_lim)
for r in T4: print(r)
