import numpy as np, pandas as pd
from scipy.stats import wilcoxon
CTRL = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC"]
df = pd.read_csv("../results/scenario_runs.csv")
df["nadir_abs"] = df.nadir_Hz.abs()
M = ["nadir_abs", "rocof_Hz_s", "settle_s", "iae_Hz_s", "dV_max_pu", "P_peak_pu", "dP_end_pu"]
summ = df.groupby(["scenario", "event", "controller"])[M].agg(["mean", "std"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for (s, e), g in df.groupby(["scenario", "event"]):
    print(f"\n== {s} event {e}")
    t = g.groupby("controller")[M].mean().reindex(CTRL)
    print(t.round(4))
    a = g[g.controller == "AMPC"].sort_values("seed")
    for c in ["Droop", "VSG", "MPC", "AMPC-NS"]:
        b = g[g.controller == c].sort_values("seed")
        p = wilcoxon(a.nadir_abs.values, b.nadir_abs.values).pvalue
        p2 = wilcoxon(a.iae_Hz_s.values, b.iae_Hz_s.values).pvalue
        print(f"  AMPC vs {c}: nadir p={p:.4f}  IAE p={p2:.4f}")
summ.to_csv("../results/scenario_summary.csv")
print("\nsolve ms:", df.groupby("controller")[["solve_ms", "solve_ms_p99"]].mean().round(3))
mc = pd.read_csv("../results/montecarlo_runs.csv")
mc["nadir_abs"] = mc.nadir_Hz.abs()
print("\n== Monte Carlo (100 cases)")
print(mc.groupby("controller")[M + ["unstable"]].agg(["mean", "std"]).reindex(CTRL).round(4).T)
piv = mc.pivot(index="case", columns="controller", values="nadir_abs")
pivi = mc.pivot(index="case", columns="controller", values="iae_Hz_s")
for c in ["Droop", "VSG", "MPC", "AMPC-NS"]:
    print(f"AMPC vs {c}: nadir better in {np.mean(piv.AMPC < piv[c])*100:.0f}% p={wilcoxon(piv.AMPC, piv[c]).pvalue:.2e}; median nadir reduction {np.median((piv[c]-piv.AMPC)/piv[c])*100:.1f}%; IAE better {np.mean(pivi.AMPC<pivi[c])*100:.0f}% p={wilcoxon(pivi.AMPC, pivi[c]).pvalue:.2e}")
# by inertia band
mc["Hband"] = pd.cut(mc.H, [1, 2, 3.5, 5], labels=["H 1-2 s", "H 2-3.5 s", "H 3.5-5 s"])
print(mc.groupby(["Hband", "controller"]).nadir_abs.mean().unstack().reindex(columns=CTRL).round(4))
