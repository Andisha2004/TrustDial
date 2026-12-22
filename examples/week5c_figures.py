"""Week 5c: the two figures of docs/WRITEUP.md.

    python examples/week5_benchmark.py --out results   # writes results/benchmark_rows.csv (git-ignored)
    python examples/week5c_figures.py

Figure 1 needs no data (worst-case paths). Figure 2 reads results/benchmark_rows.csv.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trustdial import AdaPO, ProfileAlgorithm, SunOneWay, one_way_trading_ratio, rise_then_crash, run, tolerance_profile

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="results/benchmark_rows.csv")
ap.add_argument("--out", default="docs/figures")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})
GREY = "#6B6B6B"

# ---------------------------------------------------------------- Figure 1
L, U, r, P = 1.0, 100.0, 4.0, 67.8
a = one_way_trading_ratio(U / L)
lam = 1 - (r - a) / (U / L - a)  # Sun et al. with robustness exactly r
prof = tolerance_profile(L, U, P, r, tolerance=0.1)
peaks = np.unique(np.concatenate([np.linspace(1.5, 100, 140), [0.9 * P, 0.95 * P, 0.999 * P, P, 1.001 * P, 1.05 * P, 1.099 * P]]))
styles = {"PROFILE": ("#C2410C", "-", 2.0), "Sun et al. (Pareto-optimal)": ("#1F5FA8", "--", 1.3), "ADA-PO": ("#5B8C3A", "-.", 1.3)}
curves = {k: [] for k in styles}
for pk in peaks:
    inst = rise_then_crash(L, U, float(pk), n_rise=5000)
    for name, alg in zip(curves, (ProfileAlgorithm(prof), SunOneWay(lam), AdaPO(r))):
        curves[name].append(run(alg, inst, prediction=P).ratio)

fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.axvspan(prof.breakpoints[1], prof.breakpoints[2], color="#EEEEEE", zorder=0)
bx = np.r_[prof.breakpoints[0], np.repeat(prof.breakpoints[1:-1], 2), prof.breakpoints[-1]]
ax.plot(bx, np.repeat(prof.ratios, 2), color=GREY, lw=1, ls=":", zorder=1)
for k, (c, ls, lw) in styles.items():
    ax.plot(peaks, curves[k], color=c, ls=ls, lw=lw, label=k, zorder=3)
ax.axvline(P, color="black", lw=0.8, zorder=2)
ax.text(P - 0.8, 1.05, f"forecast P = {P}", fontsize=8, va="bottom", ha="right")
ax.text(prof.breakpoints[1] - 0.8, 4.08, "PROFILE's promise (dotted)", fontsize=8, color=GREY, va="bottom", ha="right")
ax.text(0.02, 0.97, "↓ lower = better", transform=ax.transAxes, fontsize=8, color=GREY, va="top")
band = (peaks >= prof.breakpoints[1]) & (peaks < prof.breakpoints[2])
w = {k: max(np.array(v)[band]) for k, v in curves.items()}
ax.set_title(f"Inside ±10% of the forecast, PROFILE's worst case is {w['PROFILE']:.2f}; "
             f"Sun et al.'s {w['Sun et al. (Pareto-optimal)']:.2f}; ADA-PO's {w['ADA-PO']:.2f}")
ax.set_xlabel("Where the week's highest price lands (rates in [1, 100])")
ax.set_ylabel("Competitive ratio (best price / revenue)")
ax.set_xlim(0, 101)
ax.set_ylim(0.9, 4.45)
ax.legend(loc="lower left", bbox_to_anchor=(0.08, 0.02))
fig.savefig(out / "fig1_profile_vs_pareto.png")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
rows = pd.read_csv(args.rows)
q = rows[rows.in_range & (rows.crash_prob == 0.3)]
q = q[((q.forecaster == "-") & (q.family == "one-way")) |
      ((q.forecaster == "gbm-q0.3") & ((q.family == "one-way") | (q.rule == "follow-forecast")))]
s = q.groupby(["asset", "rule"]).ratio.agg(["mean", "max", "count"])
fam = {"sun-one-way": ("Sun et al.", "#1F5FA8", "o"), "profile": ("PROFILE", "#C2410C", "s"), "ada-po": ("ADA-PO", "#5B8C3A", "^")}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
for ax, (asset, name), letter in zip(axes, [("BTCUSDT", "Bitcoin"), ("ETHUSDT", "Ethereum")], "ab"):
    g = s.loc[asset]
    for key, (lab, c, m) in fam.items():
        pts = g.loc[[f"{key}(lam={x})" for x in ("0.25", "0.5", "0.75")]]
        ax.plot(pts["mean"], pts["max"], color=c, lw=1, zorder=2)
        ax.scatter(pts["mean"].iloc[:1], pts["max"].iloc[:1], facecolor="white", edgecolor=c, marker=m, s=30, zorder=4)
        ax.scatter(pts["mean"].iloc[1:], pts["max"].iloc[1:], color=c, marker=m, s=30, zorder=3,
                   label=lab + " (λ = 0.25 open → 0.75)" if letter == "a" else None)
    for rule, lab, m in [("twap", "TWAP (sell evenly)", "D"), ("one-way-threshold", "One-way threshold (no forecast)", "v"),
                         ("follow-forecast", "Follow the forecast", "X")]:
        ax.scatter(g.loc[rule, "mean"], g.loc[rule, "max"], color="#4D4D4D", marker=m, s=34, zorder=3,
                   label=lab if letter == "a" else None)
    ax.set_title(f"{name}: {int(g['count'].iloc[0])} weeks inside range")
    ax.set_xlabel("Mean ratio")
    ax.margins(0.08)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
axes[0].set_ylabel("Worst ratio")
axes[0].text(0.98, 0.03, "↓ lower = better (both axes)", transform=axes[0].transAxes, fontsize=8, color=GREY, ha="right")
fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(bottom=0.3, wspace=0.28)
fig.savefig(out / "fig2_mean_vs_worst.png")
plt.close(fig)
print(f"wrote {out}/fig1_profile_vs_pareto.png and {out}/fig2_mean_vs_worst.png")
