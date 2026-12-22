"""Rerun the synthetic experiments of Elenter et al. (2024), Section 6, Figures 2b and 2c.

    python examples/elenter2024_section6_check.py

Rates in [1, 100], robustness 4, a +-10% tolerance profile. Worst-case paths
rise from 1 to the peak in steps of 0.01 and then crash to 1, as in the paper.
"PO" is Sun et al.'s Pareto-optimal one-way rule with robustness exactly 4.
Figure 2c's "relative improvement" is not defined in the paper; we use
(PO - PROFILE) / PO, with 100 random (forecast, peak) pairs (seed 0).
"""

import numpy as np

from trustdial import AdaPO, Instance, ProfileAlgorithm, SunOneWay, run, tolerance_profile
from trustdial.bounds import sun_one_way_tradeoff
from trustdial.thresholds import bisect

M, R = 100.0, 4.0
lam = bisect(lambda x: sun_one_way_tradeoff(M, x)[1] - R, 0.0, 1.0)
eta, _ = sun_one_way_tradeoff(M, lam)
po = SunOneWay(lam)
profile = ProfileAlgorithm(lambda L, U, P: tolerance_profile(L, U, P, R, 0.1))


def worst_path(peak: float, step: float = 0.01) -> Instance:
    return Instance(np.r_[np.arange(1.0, peak, step), peak, 1.0], 1.0, M)


print(f"Sun et al. with robustness {R}: lambda = {lam:.6f}, Pareto consistency c({R:g}) = {eta:.4f}")
print("Figure 2b (forecast 67.8):")
P = 67.8
for f in (0.9, 0.99, 0.999, 1.0, 1.05, 1.1):
    inst = worst_path(f * P)
    print(f"  peak {f:5.3f} x P: PO {run(po, inst, P).ratio:.3f}  PROFILE {run(profile, inst, P).ratio:.3f}"
          f"  ADA-PO {run(AdaPO(R), inst, P).ratio:.3f}")

rng = np.random.default_rng(0)
rel, below = [], []
for _ in range(100):
    P = rng.uniform(1, M)
    peak = min(rng.uniform(0.9 * P, 1.1 * P), M)
    a, b = run(po, worst_path(peak), P).ratio, run(profile, worst_path(peak), P).ratio
    rel.append((a - b) / a)
    below.append(peak < P)
rel, below = np.array(rel), np.array(below)
print("Figure 2c (100 random forecasts and peaks):")
print(f"  mean relative improvement of PROFILE over PO: {rel.mean():.1%}")
print(f"  peak below forecast: {rel[below].min():.1%} to {rel[below].max():.1%} ({below.sum()} cases)")
print(f"  peak above forecast: {rel[~below].min():.1%} to {rel[~below].max():.1%} ({(~below).sum()} cases)")
