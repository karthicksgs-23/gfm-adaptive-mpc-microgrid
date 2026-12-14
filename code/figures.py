import pickle, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import wilcoxon

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3})
CTRL = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC"]
COL = {"Droop": "#000000", "VSG": "#E69F00", "MPC": "#0072B2", "AMPC-NS": "#CC79A7", "AMPC": "#D55E00"}
LS = {"Droop": "-", "VSG": ":", "MPC": "--", "AMPC-NS": "-.", "AMPC": "-"}
TR = pickle.load(open("../results/traces_seed1.pkl", "rb"))
OUT = "../figures/"

# ---------- Fig 1 architecture
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333", lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6)
def arr(x1, y1, x2, y2, t="", dy=1.4):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333"))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, t, ha="center", fontsize=6.6, style="italic")
box(1, 30, 17, 11, "Measure\n$f$, $P$, $Q$, $V$\n(20 ms)", "#E8EEF7")
box(24, 30, 19, 11, "Learn\nRLS on ARX(3,3)\n$\\hat\\theta_k$, $\\lambda_k$", "#E8EEF7")
box(49, 30, 22, 11, "Supervise (agent)\nevent freeze, guard,\n$\\hat H$-based weights", "#FCE9DC")
box(77, 30, 21, 11, "Plan\nbox-QP MPC, $N$=50\n(BVLS)", "#E8EEF7")
box(77, 6, 21, 13, "Act\n$P_{ref}$ to PSC droop core\n$E_{ref}$ to EMF", "#E8EEF7")
box(30, 4, 38, 17, "Islanded microgrid\ngenset (inertia $H$, governor), PV,\nload, GFM battery inverter behind $X_f$", "#EFF5E9")
arr(18, 35.5, 24, 35.5); arr(43, 35.5, 49, 35.5); arr(71, 35.5, 77, 35.5, "$q_r(\\hat H)$")
arr(87.5, 30, 87.5, 19); arr(77, 12.5, 68, 12.5, "$P_{ref}, E_{ref}$")
arr(30, 12.5, 9.5, 12.5); arr(9.5, 12.5, 9.5, 30)
ax.text(19.5, 14, "measurements", fontsize=6.6, style="italic", ha="center")
ax.annotate("", (36, 30), (60, 30), arrowprops=dict(arrowstyle="-|>", lw=0.6, ls="--", color="#D55E00", connectionstyle="arc3,rad=0.35"))
ax.text(48, 24.2, "freeze / forgetting / reject", fontsize=6.4, color="#D55E00", ha="center")
fig.savefig(OUT + "fig1_architecture.png", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 2 S2 low inertia time series
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3))
for c in ["Droop", "MPC", "AMPC-NS", "AMPC"]:
    L = TR[("S2 Low inertia", c)]["log"]
    m = (L["t"] >= 9.5) & (L["t"] <= 15)
    axs[0].plot(L["t"][m] - 10, L["f"][m] * 50, LS[c], color=COL[c], label=c)
    axs[1].plot(L["t"][m] - 10, L["P"][m], LS[c], color=COL[c], label=c)
axs[0].set_xlabel("Time after load step (s)"); axs[0].set_ylabel("Frequency deviation (Hz)")
axs[1].set_xlabel("Time after load step (s)"); axs[1].set_ylabel("GFM active power (pu)")
axs[0].set_title("(a)", fontsize=9); axs[1].set_title("(b)", fontsize=9)
axs[1].legend(fontsize=7, ncol=1, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "fig2_lowinertia.png"); plt.close(fig)

# ---------- Fig 3 S5 genset trip with inertia estimate
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3))
for c in ["Droop", "MPC", "AMPC-NS", "AMPC"]:
    L = TR[("S5 Genset trip", c)]["log"]
    m = L["t"] >= 4
    axs[0].plot(L["t"][m], L["f"][m] * 50, LS[c], color=COL[c], label=c)
axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("Frequency deviation (Hz)")
axs[0].legend(fontsize=7, loc="lower left"); axs[0].set_title("(a)", fontsize=9)
L = TR[("S5 Genset trip", "AMPC")]["log"]; Hh = np.array(TR[("S5 Genset trip", "AMPC")]["H_hat"])
t = L["t"][:len(Hh)]
axs[1].plot(t, Hh, color=COL["AMPC"], label="AMPC estimate $\\hat H$")
axs[1].plot(t, np.where(t < 8.0, 4.0, 1.5), "k--", label="true $H$")
axs[1].set_xlabel("Time (s)"); axs[1].set_ylabel("Inertia constant (s)"); axs[1].set_ylim(0, 7)
axs[1].legend(fontsize=7); axs[1].set_title("(b)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig3_genset_trip.png"); plt.close(fig)

# ---------- Fig 4 Monte Carlo boxplots
mc = pd.read_csv("../results/montecarlo_runs.csv"); mc["nadir_abs"] = mc.nadir_Hz.abs()
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3))
for ax, col, lab in [(axs[0], "nadir_abs", "|Frequency nadir| (Hz)"), (axs[1], "rocof_Hz_s", "Max RoCoF (Hz/s)")]:
    data = [mc[mc.controller == c][col].values for c in CTRL]
    bp = ax.boxplot(data, tick_labels=CTRL, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(markersize=2), medianprops=dict(color="black", lw=1.2))
    for p, c in zip(bp["boxes"], CTRL):
        p.set_facecolor(COL[c]); p.set_alpha(0.35)
    ax.set_ylabel(lab); ax.tick_params(axis="x", labelsize=7.5)
axs[1].set_yscale("log")
axs[0].set_title("(a)", fontsize=9); axs[1].set_title("(b)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig4_montecarlo.png"); plt.close(fig)

# ---------- Fig 5 nadir vs inertia (MC), MPC vs AMPC
piv = mc.pivot(index="case", columns="controller", values="nadir_abs")
H = mc[mc.controller == "AMPC"].set_index("case").H
gain = (piv.MPC - piv.AMPC) / piv.MPC * 100
fig, ax = plt.subplots(figsize=(4.2, 2.4))
ax.scatter(H, gain, s=9, color=COL["AMPC"], alpha=0.7)
bins = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
cut = pd.cut(H, bins)
mb = gain.groupby(cut, observed=True).mean()
ax.plot([b.mid for b in mb.index], mb.values, "k-o", ms=3, label="bin mean")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("Inertia constant $H$ of the sampled microgrid (s)")
ax.set_ylabel("Nadir reduction vs MPC (%)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig5_gain_vs_H.png"); plt.close(fig)

# band statistics for the text
res = {}
for lo, hi in [(1, 2), (2, 3.5), (3.5, 5)]:
    idx = H[(H >= lo) & (H < hi)].index
    p = wilcoxon(piv.AMPC[idx], piv.MPC[idx]).pvalue
    res[f"{lo}-{hi}"] = dict(n=len(idx), mpc=piv.MPC[idx].mean(), ampc=piv.AMPC[idx].mean(),
                             win=float(np.mean(piv.AMPC[idx] < piv.MPC[idx])), p=p,
                             gain_mean=float(gain[idx].mean()))
print(json.dumps(res, indent=1))
json.dump(res, open("../results/mc_bands.json", "w"), indent=1)
for k in ["S2 Low inertia", "S5 Genset trip"]:
    print(k, "events", TR[(k, "AMPC")]["events"], "rejects", TR[(k, "AMPC")]["rejects"], "Hhat_end", TR[(k, "AMPC")]["H_hat"][-1])
Hh = np.array(TR[("S5 Genset trip", "AMPC")]["H_hat"]); t = np.arange(len(Hh)) * 0.02 + 0.02
print("Hhat mean 4-8 s", Hh[(t > 4) & (t < 8)].mean(), " 12-18 s", Hh[(t > 12) & (t < 18)].mean())
for lev in [3.0, 2.5, 2.0]:
    w = np.where((t > 8) & (Hh < lev))[0]
    print("first time Hhat <", lev, "after trip:", t[w[0]] - 8 if len(w) else None)
