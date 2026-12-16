import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Times New Roman","font.size":9,"axes.linewidth":.6,"lines.linewidth":1.1,"axes.grid":True,"grid.alpha":.3,"mathtext.fontset":"stix"})
s=json.load(open("../results_v4/stability.json")); f,a=plt.subplots(1,2,figsize=(6.3,2.5),sharey=True)
for ax,d,t in((a[0],0,"(a) No delay"),(a[1],2,"(b) 40 ms delay")):
    for k,c,l,n in((f"DO|0.3|{d}","#56B4E9","-.","Fixed model"),(f"MM|0.3|{d}","#009E73","-","Nearest bank model")): ax.plot(s["H"],[v[1] for v in s["res"][k]],l,color=c,marker="o",ms=2.5,label=n)
    ax.set_title(t,fontsize=9); ax.set_xlabel("True inertia constant $H$ (s)")
a[0].set_ylabel("Minimum damping ratio"); a[0].set_ylim(0,1.02); a[0].legend(fontsize=7,loc="lower right"); f.tight_layout(); f.savefig("../figures_v4/fig8_stability.png",dpi=300)
for k in ("DO|0.3|0","MM|0.3|0","DO|0.3|2","MM|0.3|2"): print(k,[(h,round(v[1],2)) for h,v in zip(s["H"],s["res"][k])])
