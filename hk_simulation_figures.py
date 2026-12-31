"""Figures of the simulation experiments (reads hk_sim_summary.csv written by hk_simulations.py).

Usage: python hk_simulation_figures.py --summary results_dir/hk_sim_summary.csv --out results_dir
Writes fig_freezing_time.png, fig_groups.png and fig_spread.png: rows are network models,
columns are confidence bounds, x is the share of stubborn agents, lines are the two
placements; markers are means over 100 runs, bars are 95% percentile-bootstrap intervals.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
})

NETS = [("ER", "Erdős–Rényi"), ("WS", "Watts–Strogatz"), ("BA", "Barabási–Albert")]
SIGMAS = [0.1, 0.2, 0.3]
STYLE = {"hubs": dict(color="#0072B2", marker="o", ls="-", label="stubborn agents at hubs"),
         "random": dict(color="#D55E00", marker="s", ls="--", label="stubborn agents at random nodes")}
METRICS = {
    "freezing_time": ("Freezing time (steps)", True, "fig_freezing_time.png"),
    "groups": ("Groups of regular agents", False, "fig_groups.png"),
    "spread": ("SD of final regular opinions", False, "fig_spread.png"),
}


def plot_metric(summ, metric, figsize=(7.2, 6.4)):
    ylabel, logy, _ = METRICS[metric]
    fig, axes = plt.subplots(3, 3, figsize=figsize, sharex=True, sharey="row", layout="constrained")
    for r, (net, net_name) in enumerate(NETS):
        for c, sig in enumerate(SIGMAS):
            ax = axes[r, c]
            d = summ[(summ.network == net) & np.isclose(summ.sigma, sig)]
            base = d[d.share == 0].iloc[0]
            for pl, st in STYLE.items():
                dp = pd.concat([base.to_frame().T, d[d.placement == pl]]).sort_values("share")
                x = dp.share.astype(float).values * 100
                m = dp[metric + "_mean"].astype(float).values
                lo = dp[metric + "_lo"].astype(float).values; hi = dp[metric + "_hi"].astype(float).values
                ax.errorbar(x, m, yerr=[m - lo, hi - m], color=st["color"], marker=st["marker"],
                            ls=st["ls"], lw=1.2, ms=4, capsize=2, elinewidth=0.8,
                            label=st["label"] if (r == 0 and c == 0) else None)
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            ax.set_xticks([0, 5, 10, 20])
            ax.margins(0.06)
            if r == 0:
                ax.set_title(f"σ = {sig}")
            if c == 0:
                ax.set_ylabel(f"{net_name}\n{ylabel}")
            if r == 2:
                ax.set_xlabel("Stubborn agents (% of n)")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="hk_sim_summary.csv")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    summ = pd.read_csv(a.summary)
    for metric, (_, _, fname) in METRICS.items():
        fig = plot_metric(summ, metric)
        fig.savefig(os.path.join(a.out, fname), dpi=400, bbox_inches="tight")
        plt.close(fig)
