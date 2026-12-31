"""Render vector PDF and 300-dpi PNG figures using the exported CSV tables."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyze import DATA, HERE, MODELS, SEEDS, TARGETS, P

OUT = HERE / "figures"
INK, MUTED, GRID = "#172d40", "#425e70", "#d9e3e7"
PALETTE = ("#2162a1", "#cc581b", "#007e68")
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titlecolor": INK,
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.axisbelow": True, "ytick.color": MUTED, "xtick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
})


def read(name):
    with (DATA / (name+".csv")).open() as source:
        return list(csv.DictReader(source))


def header(fig, title, sub):
    fig.text(.035, .953, title, weight="bold", fontsize=16, va="top")
    fig.text(.035, .89, sub, color=MUTED, va="top", fontsize=9)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def primary():
    records = {(r["model"], int(r["seed"])): r for r in read("primary")}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 7.5), sharey=True)
    fig.subplots_adjust(left=.15, right=.974, top=.78, bottom=.115, wspace=.14)
    header(fig, "First observed attainment of 2.0 nats per token",
           "Open markers show the preceding evaluation above target. Filled markers show the first evaluation at or below it.")
    fig.legend([Line2D([], [], color=c, marker="o", lw=1.5, ms=4) for c in PALETTE],
               [f"Seed {s}" for s in SEEDS], loc="upper left", bbox_to_anchor=(.026, .87), ncol=3)
    order = ["C3", "B3", "A3", "D1", "B2", "C2", "A2", "D2", "C1", "B1", "A1"]
    specs = [("tokens", 1e6, "Training tokens (millions)", [0, 2, 4, 6], 7),
             ("estimated_flops", 1e12, "Estimated FLOPs (trillions)", [0, 25, 50, 75, 100], 100),
             ("train_seconds", 1, "Training time (seconds)", [0, 5, 10, 15, 20, 25, 30], 30)]
    for ax, (key, scale, title, ticks, limit) in zip(axes, specs):
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlim(0, limit)
        ax.set_xticks(ticks)
        ax.set_ylim(10.55, -.55)
        ax.grid(axis="x", color=GRID, lw=.6)
        for i, model in enumerate(order):
            if i % 2 == 0:
                ax.axhspan(i-.49, i+.49, color="#f1f5f7", zorder=-2)
            for j, seed in enumerate(SEEDS):
                r = records[model, seed]
                y = i + (j-1)*.235
                a, b = [float(r[key+"_"+side])/scale for side in ("lo", "hi")]
                ax.plot([a,b], [y,y], lw=1.6, color=PALETTE[j])
                ax.scatter([a,b], [y,y], s=14, facecolors=["white", PALETTE[j]],
                           edgecolors=PALETTE[j], linewidths=1, zorder=3)
    axes[0].set_yticks(range(11), [f"{m}    {P['shapes'][m][0]} × {P['shapes'][m][1]}" for m in order])
    fig.text(.035,.044,"Rows give model and layers × width. Intervals reflect the evaluation schedule. Marker positions are measured endpoints.",color=MUTED)
    save(fig, "primary")


def curves():
    records = read("validation")
    series = {(m,s): [r for r in records if r["model"] == m and int(r["seed"]) == s]
              for m in MODELS for s in SEEDS}
    fig, axes = plt.subplots(4,3,figsize=(12.6,11.6),sharex="col",sharey=True)
    fig.subplots_adjust(left=.073,right=.98,top=.821,bottom=.10,wspace=.095,hspace=.36)
    fig.text(.035,.973,"Learning curves across three budgets",fontsize=16,weight="bold",va="top")
    fig.text(.035,.93,"Each line joins one replicate’s scheduled evaluations. The dashed rule marks 2.0 nats per token. All horizontal axes are logarithmic.",color=MUTED)
    groups = [("A1","A2","A3"),("B1","B2","B3"),("C1","C2","C3"),("D2","B2","D1")]
    specs = [("tokens",1e6,"Training tokens (millions)", [.01,.1,1,10,80]),
             ("estimated_flops",1e12,"Estimated FLOPs (trillions)", [.01,.1,1,10,100,1000]),
             ("train_seconds",1,"Training seconds", [.1,1,10,100,500])]
    for i, group in enumerate(groups):
        for j, (key, factor, title, ticks) in enumerate(specs):
            ax=axes[i,j]
            ax.set_xscale("log")
            ax.set_xticks(ticks,[f"{n:g}" for n in ticks])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=.55)
            ax.axhline(2, lw=.9, color=MUTED, ls="--")
            ax.set_ylim(.48,5.45)
            if i==0:
                ax.set_title(title, pad=42)
            if j==0:
                ax.set_ylabel("Loss (nats/token)")
                row_title=["2 layers","4 layers","8 layers","Matched"][i]
                ax.text(0,(1.18 if i==0 else 1.06),row_title,transform=ax.transAxes,weight="bold")
                for k,m in enumerate(group):
                    ax.text(.34+k*.227,(1.18 if i==0 else 1.06),f"{m} · {P['shapes'][m][1]}",color=PALETTE[k],
                            transform=ax.transAxes,weight="bold")
            for k,m in enumerate(group):
                for seed in SEEDS:
                    trace=series[m,seed][1:]
                    ax.plot([float(r[key])/factor for r in trace],
                            [float(r["validation_loss"]) for r in trace],
                            color=PALETTE[k],lw=1,alpha=.71)
            if j==0 and i==0:
                top=ax.secondary_xaxis("top", functions=(lambda x:x*1e6/8192,lambda x:x*8192/1e6))
                top.set_xticks([1,10,100,1000,10000],["1","10","100","1k","10k"])
                top.minorticks_off()
    fig.text(.073,.89,"Top scale on the first panel gives optimizer steps. Row labels give model · width. Matched depths are 16, 4 and 1.",color=MUTED)
    fig.text(.073,.027,"Step zero is omitted on log axes. Three seed traces per color can overlap. The matched row reuses B2. Curves end at each run’s own budget.",color=MUTED)
    save(fig,"curves")


def attainment():
    records = read("target_summary")
    counts = {(r["model"],float(r["target"])):int(r["attained"]) for r in records}
    targets=sorted(TARGETS, reverse=True)
    matrix=np.array([[counts[m,t] for t in targets] for m in MODELS])
    fig,ax=plt.subplots(figsize=(8,6.4))
    fig.subplots_adjust(left=.17,right=.961,top=.74,bottom=.115)
    header(fig, "Attainment by the end of training",
           "Number of seeds reaching each validation target within 10,000 updates. Each cell includes three runs.")
    ax.imshow(matrix,aspect="auto",cmap=mpl.colors.ListedColormap(["#f2eeee","#f6cd98","#90d3c0","#075e5c"]),vmin=0,vmax=3)
    ax.set_xticks(range(6),[f"{t:.1f}" for t in targets])
    ax.xaxis.tick_top()
    ax.set_yticks(range(11),[f"{m}   {P['shapes'][m][0]} × {P['shapes'][m][1]}" for m in MODELS])
    ax.set_title("Validation target (nats/token)",pad=9)
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j,i,str(v),ha="center",va="center",weight="bold",color="white" if v==3 else INK)
    ax.set_xticks(np.arange(-.5,6,1),minor=True)
    ax.set_yticks(np.arange(-.5,11,1),minor=True)
    ax.tick_params(which="minor",length=0)
    ax.grid(which="minor",color="white",lw=1.2)
    fig.text(.035,.04,"2.0 is primary. Non-attaining runs are right-censored at the final evaluation.",color=MUTED)
    save(fig,"attainment")


def rates():
    phases = read("phase_summary")
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, top=.72, bottom=.22, wspace=.16)
    header(fig, "Validation loss falls fastest early in training",
           "Average decrease per million training tokens, grouped by depth. Points are three-seed means. Bars show ±1 sample SD.")
    for ax, depth, letter in zip(axes, (2,4,8), "ABC"):
        ax.set_title(f"{depth} layers")
        for j, color in enumerate(PALETTE):
            group = [r for r in phases if r["model"] == letter+str(j+1)]
            y = [float(r["per_tokens_mean"])*1e6 for r in group]
            sd = [float(r["per_tokens_sd"])*1e6 for r in group]
            ax.errorbar(np.arange(len(y))+(j-1)*.09, y, yerr=sd, lw=1.4, capsize=2,
                        color=color, marker=("o","s","^")[j], ms=4, label=f"Width {64*2**j}")
        ax.grid(axis="y", color=GRID)
        ax.set_yscale("log")
        ax.set_yticks([.001,.01,.1,1],[.001,.01,.1,1])
        ax.set_xticks(range(len(group)),["100","500","1k","2.5k","5k","7.5k","10k"])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("End of interval (step)", labelpad=8)
        ax.minorticks_off()
    axes[0].set_ylabel("Loss decrease per million tokens (log scale)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.text(.035,.042,"Each interval begins at the previous label, starting at step zero. Intervals have unequal lengths. Training uses a decaying learning rate after step 500.",fontsize=8.5,color=MUTED)
    save(fig,"rates")


def endpoints():
    records = read("final")
    order = sorted(MODELS, key=lambda m: sum(float(r["scheduled"]) for r in records if r["model"]==m))
    fig, axes = plt.subplots(1, 2, figsize=(10,6.8), sharey=True, gridspec_kw={"width_ratios":[1.5,1]})
    fig.subplots_adjust(left=.13, right=.967, top=.76, bottom=.13, wspace=.13)
    header(fig, "Final validation loss at 81.92 million tokens",
           "All models trained for 10,000 updates. Lower loss is better. The right panel uses paired differences within each seed.")
    for ax in axes:
        ax.grid(axis="x", color=GRID,lw=.6)
        ax.set_ylim(len(order)-.5,-.5)
        for i in range(0,len(order),2):
            ax.axhspan(i-.5,i+.5,color="#f1f5f7",zorder=-1)
    axes[0].set_yticks(range(len(order)),[f"{m}   {P['shapes'][m][0]} × {P['shapes'][m][1]}" for m in order])
    axes[0].set_title("Scheduled validation · nats per token",loc="left",pad=9)
    axes[1].set_title("Full split minus scheduled · nats per token",loc="left",pad=9)
    axes[1].axvline(0,ls="--",lw=.9,color=MUTED)
    for i,m in enumerate(order):
        rows = [r for r in records if r["model"]==m]
        for j,key in enumerate(("scheduled","difference")):
            values=np.array([float(r["scheduled"]) if j==0 else float(r["full"])-float(r["scheduled"]) for r in rows])
            ax=axes[j]
            ax.errorbar(values.mean(),i,xerr=values.std(ddof=1),color=INK,lw=1.4,capsize=3,marker="|",ms=9)
            for k,val in enumerate(values):
                ax.scatter(val,i+(k-1)*.2,s=17,color=PALETTE[k],zorder=4)
    fig.legend([Line2D([],[],color=c,ls="",marker="o",ms=5) for c in PALETTE]+
               [Line2D([],[],color=INK,marker="|")],["Seed 11","Seed 22","Seed 33","Mean ±1 sample SD"],
               bbox_to_anchor=(.027,.85),loc="upper left",ncol=4)
    fig.text(.035,.035,"Rows show model and layers × width. Full-split scoring covers every predictable validation token once with reset context.",color=MUTED)
    save(fig,"final")


def matched():
    fig, axes = plt.subplots(1,2,figsize=(11,5.4),gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(left=.084,right=.966,bottom=.19,top=.725,wspace=.38)
    header(fig, "Similar parameter counts, different learning trajectories",
           "D1 · 1 × 256, 832k parameters       B2 · 4 × 128, 810k       D2 · 16 × 64, 800k")
    traces = read("validation")
    for i,m in enumerate(("D1","B2","D2")):
        for seed in SEEDS:
            rows=[r for r in traces if r["model"]==m and int(r["seed"])==seed and int(r["step"])>=100]
            axes[0].plot([int(r["step"]) for r in rows],[float(r["validation_loss"]) for r in rows],
                         lw=1.2,color=PALETTE[i],alpha=.8,label=m if seed==11 else None)
    axes[0].axhline(2, color=MUTED, ls="--", lw=.9)
    axes[0].set_xscale("log")
    axes[0].set_xticks([100,250,500,1000,2500,5000,10000],["100","250","500","1k","2.5k","5k","10k"])
    axes[0].set_ylabel("Validation loss (nats/token)")
    axes[0].set_xlabel("Optimizer step (log scale)")
    axes[0].legend(ncol=3, loc="upper right", columnspacing=1)
    axes[0].set_title("A   Scheduled loss, steps 100–10,000",loc="left")
    ax = axes[1]
    keys = ["250","500","1000","2500","5000","7500","10000"]
    ax.axvline(0,color=MUTED,ls="--",lw=1)
    for j,m in enumerate(("D1","D2")):
        for seed,marker in zip(SEEDS,("o","s","^")):
            vals = {(r["model"], r["step"]):float(r["validation_loss"]) for r in traces if int(r["seed"])==seed}
            delta = [vals[m,s]-vals["B2",s] for s in keys]
            ax.scatter(delta,np.arange(len(keys))+.14*(2*j-1),s=20,color=PALETTE[j*2],
                       marker=marker,alpha=.8,label=m+" − B2" if seed==11 else None)
    ax.set_yticks(range(len(keys)),[f"{int(k):,}" for k in keys])
    ax.set_ylim(6.7,-.7)
    ax.set_xlabel("Paired loss difference (nats/token)")
    ax.set_ylabel("Optimizer step")
    ax.set_title("B   Difference from B2 by seed",loc="left")
    for axis in axes:
        axis.grid(color=GRID,lw=.6)
        axis.minorticks_off()
    fig.text(.035,.041,"Left of zero favors D1 or D2. Right of zero favors B2. Circles, squares and triangles mark seeds 11, 22 and 33.",color=MUTED)
    save(fig,"matched")


if __name__ == "__main__":
    primary()
    curves()
    rates()
    attainment()
    matched()
    endpoints()
