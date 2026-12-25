"""python figure.py results forced_break.png     (reads simulation_results.csv and all_in_view_results.csv)"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, GREY, OR, GREEN, PUR = "#0B63B5", "#6B6B6B", "#B8500B", "#2A7F62", "#7A4FA3"
METHODS = [("naive", "Unadjusted", GREY, "o"), ("OLS", "Regression", OR, "s"), ("causal forest", "Causal forest", GREEN, "^"),
           ("CausalPFN", "CausalPFN, default", BLUE, "D"), ("CausalPFN all in view", "CausalPFN, all lifters", PUR, "v")]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (m - h), 100 * (m + h)


def draw(folder):
    r = pd.concat([pd.read_csv(f"{folder}/simulation_results.csv"), pd.read_csv(f"{folder}/all_in_view_results.csv")], ignore_index=True)
    r["err"], r["hit"] = r.est - r.truth, (r.lo <= r.truth) & (r.truth <= r.hi)
    big = r[r.n == r.n.max()]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.08, 3.15), layout="constrained", width_ratios=[1.15, 1, 1.25])
    for i, (m, name, col, mk) in enumerate(METHODS):
        q = big[big.method == m]; lo, mid, hi = q.err.quantile([.025, .5, .975])
        a.errorbar(q.err.mean(), i, xerr=[[q.err.mean() - lo], [hi - q.err.mean()]], fmt=mk, color=col, ms=5, lw=1.3)
        p = 100 * q.hit.mean(); l, h = wilson(q.hit.sum(), len(q))
        b.errorbar(p, i, xerr=[[max(p - l, 0)], [max(h - p, 0)]], fmt=mk, color=col, ms=5, lw=1.3)
    a.axvline(0, color="black", lw=.8, zorder=0); b.axvline(95, color="black", lw=.8, ls="--", zorder=0)
    for x in (a, b): x.set(yticks=range(5), ylim=(4.5, -.5)); x.grid(axis="x", color="#E3E3E3", lw=.6); x.set_axisbelow(True)
    a.set_yticklabels([m[1] for m in METHODS]); b.set_yticklabels([])
    a.set(xlabel="Error in the average effect\n(points)"); b.set(xlabel="Intervals that contain\nthe truth (%)", xlim=(-4, 104), xticks=[0, 25, 50, 75, 95])
    h = r[r.scenario == "older lose more"]; sizes = sorted(h.n.unique()); last = len(sizes) - 1
    for m, name, col, mk in METHODS[2:]:
        v = [h[(h.method == m) & (h.n == n)].pehe.mean() for n in sizes]
        c.plot(range(len(sizes)), v, mk + "-", color=col, ms=5, lw=1.3); c.text(last + .1, v[-1], name, color=col, fontsize=8, va="center")
    k = h[(h.method == "OLS") & (h.n == sizes[-1])].pehe_const.mean()
    c.plot([-.2, last + .05], [k, k], color="black", lw=.8, ls=":"); c.text(last + .1, k, "Same effect for all", fontsize=8, va="center")
    c.set(xticks=range(len(sizes)), xticklabels=[f"{n:,}" for n in sizes], xlim=(-.2, last + 1.15), ylim=(0, 2.7), ylabel="Error in individual effects (points)")
    c.set_xlabel("Lifters in the dataset", x=.27)
    return fig, (a, b, c)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = draw(sys.argv[1])
    for ax, t, x in zip(axes, "abc", (-.62, -.08, -.2)): ax.text(x, 1.03, t, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(sys.argv[2], dpi=400, bbox_inches="tight")
