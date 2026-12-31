"""Figure of the check of Glass and Glass (2021) at confidence bound 0.5.

Reads simulations/audit/glass_audit_summary.csv (written by hk_audit_glass2021.py) and writes
simulations/audit/fig_glass_audit.png: mean followers of group one under the tolerance rule (a)
and at the candidate limit (b), and the number of runs whose follower count changes (c).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})

df = pd.read_csv("simulations/audit/glass_audit_summary.csv")
d = df[df.eps == 0.5]
S = sorted(d.w1.unique())

def mat(col):
    M = np.full((len(S), len(S)), np.nan)
    for _, r in d.iterrows():
        M[S.index(r.w2), S.index(r.w1)] = r[col]
    return M

panels = [(mat("f1_stop"), "Tolerance rule", "viridis"),
          (mat("f1_lim"), "Candidate limit", "viridis"),
          (mat("runs_count_changed"), "Runs with a changed count", "magma_r")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
labs = [str(s) for s in S]
ims = []
for k, (ax, (M, title, cmap)) in enumerate(zip(axs, panels)):
    ims.append(ax.imshow(M, origin="lower", cmap=cmap, vmin=0, vmax=200, aspect="equal"))
    ax.set_xticks(range(len(S))[::2]); ax.set_xticklabels(labs[::2])
    ax.set_yticks(range(len(S))[::2]); ax.set_yticklabels(labs[::2] if k == 0 else [])
    ax.set_xlabel("size of group one")
    if k == 0:
        ax.set_ylabel("size of group two")
    ax.set_title(title)
    ax.text(-0.32 if k == 0 else -0.1, 1.02, "abc"[k], transform=ax.transAxes,
            fontweight="bold", fontsize=10, va="bottom")
fig.colorbar(ims[1], ax=axs[:2], shrink=0.75, location="bottom").set_label("mean number of followers of group one")
fig.colorbar(ims[2], ax=axs[2], shrink=0.75, location="bottom").set_label("runs, of 200")
fig.savefig("simulations/audit/fig_glass_audit.png")
