import pickle, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3, "mathtext.fontset": "stix"})
C = ["Droop", "VSG", "MPC", "AMPC-NS", "AMPC", "DO-MPC", "MM-AMPC"]
COL = {"Droop": "#000000", "VSG": "#E69F00", "MPC": "#0072B2", "AMPC-NS": "#CC79A7", "AMPC": "#D55E00", "DO-MPC": "#56B4E9", "MM-AMPC": "#009E73"}
LS = {"Droop": ":", "VSG": ":", "MPC": "--", "AMPC-NS": "-.", "AMPC": "-", "DO-MPC": "-.", "MM-AMPC": "-"}
O = "../figures_v4/"; R = "../results_v4/"
tr = lambda s, c: pickle.load(open(f"{R}trace_{s}_{c}.pkl", "rb"))
d = pd.read_csv(R + "runs.csv"); d["nadir"] = d.nadir_Hz.abs(); B = d[d.study == "B"].copy(); B["case"] = B.case.astype(int)
def done(f, n): f.tight_layout(); f.savefig(O + n); plt.close(f)
# Fig 1
f, ax = plt.subplots(figsize=(6.4, 3.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")
def box(x, y, w, h, t, fc, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec="#333", lw=0.7)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(*p):
    for (a, b), (c, e) in zip(p[:-2], p[1:-1]): ax.plot([a, c], [b, e], color="#333", lw=0.8)
    ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333", shrinkA=0, shrinkB=0))
box(1, 30, 14, 13, "Measure\n$f$, $P$, $Q$, $V$\n(20 ms)", "#E8EEF7")
ax.text(44, 55.5, "Method A: AMPC", ha="center", fontsize=8, weight="bold"); box(22, 41.5, 18, 11, "RLS on\nARX(3,3) model", "#FCE9DC"); box(47, 41.5, 22, 11, "Supervisor\nfreeze, reject, $\\hat H$", "#FCE9DC")
ax.text(44, 34.5, "Method B: MM-AMPC", ha="center", fontsize=8, weight="bold"); box(22, 20.5, 18, 11, "15 Kalman filters\non ($H_i$, $S_i$) grid", "#DFF1EA"); box(47, 20.5, 22, 11, "Model weights\n$\\hat H$, $\\hat S$, $\\hat x$, $\\hat d$", "#DFF1EA")
box(77, 30, 21, 13, "Plan\nbounded least squares\n$N$ = 50, $q_r(\\hat H)$", "#E8EEF7"); box(77, 3, 21, 10, "Act\n$P_{ref}$, $E_{ref}$", "#E8EEF7")
box(24, 3, 42, 10, "Islanded microgrid: genset, PV, load,\nGFM inverter with PSC droop core", "#EEF2DD")
arr((15.4, 38), (18.5, 38), (18.5, 47), (21.6, 47)); arr((15.4, 35), (18.5, 35), (18.5, 26), (21.6, 26)); arr((40.4, 47), (46.6, 47)); arr((40.4, 26), (46.6, 26))
arr((69.4, 47), (73, 47), (73, 38.5), (76.6, 38.5)); arr((69.4, 26), (73, 26), (73, 34.5), (76.6, 34.5)); arr((87.5, 29.6), (87.5, 13.4)); arr((76.6, 8), (66.4, 8)); arr((23.6, 8), (8, 8), (8, 29.6))
f.savefig(O + "fig1_architecture.png", bbox_inches="tight"); plt.close(f)
# Fig 2: S2 and S4 frequency
f, a = plt.subplots(1, 2, figsize=(6.3, 2.5))
for ax, s, t in [(a[0], "S2", "(a) S2 load step"), (a[1], "S4", "(b) S4 PV cloud")]:
    for c in ["Droop", "MPC", "AMPC", "MM-AMPC"]:
        L = tr(s, c)["log"]; m = (L["t"] >= 9.5) & (L["t"] <= 15); ax.plot(L["t"][m] - 10, L["f"][m] * 50, LS[c], color=COL[c], label=c)
    ax.set_title(t, fontsize=9); ax.set_xlabel("Time after event (s)"); ax.set_ylabel("Frequency deviation (Hz)")
a[0].legend(fontsize=7); done(f, "fig2_s2_s4.png")
# Fig 3: S5
f, a = plt.subplots(1, 2, figsize=(6.3, 2.5))
for c in ["Droop", "MPC", "AMPC", "MM-AMPC"]:
    L = tr("S5", c)["log"]; m = L["t"] >= 4; a[0].plot(L["t"][m], L["f"][m] * 50, LS[c], color=COL[c], label=c)
for c in ["AMPC", "MM-AMPC"]: h = np.array(tr("S5", c)["H_hat"]); a[1].plot((np.arange(len(h)) + 1) * 0.02, h, color=COL[c], label=c)
t = np.arange(0, 26, 0.02); a[1].plot(t, np.where(t < 8, 4, 1.5), "k--", label="True $H$"); a[1].set_ylim(0, 8)
a[0].set_title("(a)", fontsize=9); a[1].set_title("(b)", fontsize=9); a[0].set_ylabel("Frequency deviation (Hz)"); a[1].set_ylabel("Inertia constant (s)")
for x in a: x.set_xlabel("Time (s)"); x.legend(fontsize=7)
done(f, "fig3_s5.png")
# Fig 4: boxplots
f, a = plt.subplots(1, 2, figsize=(6.3, 2.7))
for ax, m, l in [(a[0], "nadir", "|Frequency nadir| (Hz)"), (a[1], "rocof_Hz_s", "Maximum RoCoF (Hz/s)")]:
    bp = ax.boxplot([B[B.controller == c][m] for c in C], tick_labels=C, widths=0.55, patch_artist=True, flierprops=dict(markersize=2), medianprops=dict(color="black", lw=1.2))
    for p, c in zip(bp["boxes"], C): p.set_facecolor(COL[c]); p.set_alpha(0.45)
    ax.set_ylabel(l); ax.tick_params(axis="x", labelsize=7.5, rotation=35)
a[1].set_yscale("log"); a[1].set_yticks([0.5, 1, 2, 5, 10]); a[1].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); a[1].get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
a[0].set_title("(a)", fontsize=9); a[1].set_title("(b)", fontsize=9); done(f, "fig4_montecarlo.png")
# Fig 5: gain against H
P = B.pivot(index="case", columns="controller", values="nadir"); H = B[B.controller == "MPC"].set_index("case").H; bins = np.arange(1, 5.01, 0.5)
f, a = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
for ax, c, t in [(a[0], "AMPC", "(a) AMPC"), (a[1], "MM-AMPC", "(b) MM-AMPC")]:
    g = (P.MPC - P[c]) / P.MPC * 100; ax.scatter(H, g, s=7, color=COL[c], alpha=0.55, label="Microgrid"); mb = g.groupby(pd.cut(H, bins)).mean()
    ax.plot([b.mid for b in mb.index], mb.values, "k-o", ms=3, label="Bin mean"); ax.axhline(0, color="grey", lw=0.9); ax.set_title(t, fontsize=9); ax.set_xlabel("True inertia constant $H$ (s)"); ax.legend(fontsize=7)
a[0].set_ylabel("Nadir reduction vs MPC (%)"); done(f, "fig5_gain_vs_H.png")
# Fig 6: inertia estimates
f, a = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
for ax, c, t in [(a[0], "AMPC", "(a) AMPC"), (a[1], "MM-AMPC", "(b) MM-AMPC")]:
    g = B[B.controller == c]; ax.scatter(g.H, np.clip(g.H_hat, 0, 10), s=7, color=COL[c], alpha=0.55, label="Microgrid"); ax.plot([1, 5], [1, 5], "k--", lw=1, label="Exact"); ax.set_title(t, fontsize=9); ax.set_xlabel("True $H$ (s)"); ax.legend(fontsize=7, loc="upper left")
    print(c, "clipped above 10 s:", int((g.H_hat > 10).sum()))
a[0].set_ylabel("Estimated $\\hat H$ (s)"); done(f, "fig6_inertia.png")
# Fig 7: sweeps
S = json.load(open(R + "stats.json"))["C"]; f, a = plt.subplots(1, 3, figsize=(6.4, 2.5), sharey=False)
for ax, o, v, x, l, t in [(a[0], "delay", ["0", "1", "2", "3"], [0, 20, 40, 60], "Control delay (ms)", "(a)"), (a[1], "noise", ["1", "3", "10"], [1, 3, 10], "Noise multiplier", "(b)"), (a[2], "pv", ["0.005", "0.015", "0.03", "0.045"], [.005, .015, .03, .045], "PV fluctuation (pu)", "(c)")]:
    for c, mk in [("Droop", "s"), ("MPC", "^"), ("AMPC", "o"), ("DO-MPC", "v"), ("MM-AMPC", "D")]: ax.plot(x, [S[f"{o}|{k}|{c}|abs"][0] for k in v], LS[c], marker=mk, ms=3.2, color=COL[c], label=c)
    ax.set_xlabel(l); ax.set_title(t, fontsize=9)
a[1].set_xscale("log"); a[1].set_xticks([1, 3, 10]); a[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); a[1].get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter()); a[0].set_ylabel("Mean |nadir| (Hz)")
h, l = a[0].get_legend_handles_labels(); f.tight_layout(rect=(0, 0.09, 1, 1)); f.legend(h, l, loc="lower center", ncol=5, fontsize=7.5, frameon=False); f.savefig(O + "fig7_sweeps.png"); plt.close(f)
