"""Week 3 demo: PROFILE (smooth guarantees around a forecast) and ADA-PO.

Reproduces the set-up of Angelopoulos et al. (2024), Section 6: rates in
[1, 100], robustness r = 4, forecast 67.8, tolerance +-10%.

Run:  python examples/week3_demo.py
"""

import numpy as np

from trustdial import (
    AdaPO, Instance, ProfileAlgorithm, SunOneWay, one_way_trading_ratio, rise_then_crash, run,
    tolerance_profile,
)
from trustdial.bounds import one_way_consistency_lower_bound

L, U, r, P = 1.0, 100.0, 4.0, 67.8
theta = U / L
a = one_way_trading_ratio(theta)
lam = 1 - (r - a) / (theta - a)  # Sun et al. with robustness exactly r

prof = tolerance_profile(L, U, P, r, tolerance=0.1)
print(f"Profile: peak in [1, {prof.breakpoints[1]:.2f}) -> ratio <= {r}, "
      f"[{prof.breakpoints[1]:.2f}, {prof.breakpoints[2]:.2f}) -> <= {prof.ratios[1]:.3f}, "
      f"[{prof.breakpoints[2]:.2f}, 100] -> <= {r}")
print(f"(middle value = smallest feasible one, found by binary search with PROFILE. For comparison, "
      f"Sun et al. promise <= {one_way_consistency_lower_bound(theta, r):.3f} only when the peak is exactly P.)\n")

print("Worst-case paths (rise to the peak, then crash to 1). Ratio, lower is better:")
print("    peak | PROFILE | Sun et al. (PO) | ADA-PO")
for peak in [30.0, 0.9 * P, 0.95 * P, 0.999 * P, P, 1.05 * P, 1.099 * P, 90.0, 100.0]:
    inst = rise_then_crash(L, U, peak, n_rise=5000)
    row = [run(alg, inst, prediction=P).ratio for alg in (ProfileAlgorithm(prof), SunOneWay(lam), AdaPO(r))]
    print(f"  {peak:6.2f} | {row[0]:7.3f} | {row[1]:15.3f} | {row[2]:6.3f}")

print("\nA jumpy path that beats the forecast (real prices jump; worst cases rise smoothly):")
inst = Instance(np.array([10.0, 30.0, 55.0, 70.0, 85.0, 95.0, 20.0]), L, U)
for alg in (ProfileAlgorithm(prof), SunOneWay(lam), AdaPO(r)):
    print(f"  {alg.name:28s} ratio = {run(alg, inst, prediction=P).ratio:.3f}")
