"""Week 2 demo: the trust dial lambda of Sun et al. (2021), and its brittleness.

Run:  python examples/week2_demo.py
"""

import numpy as np

from trustdial import (
    SunMaxSearch, SunOneWay, rise_then_crash, run, sun_max_search_tradeoff, sun_one_way_tradeoff,
)

L, U = 50_000.0, 200_000.0
theta = U / L

print(f"theta = {theta:g}.  Proven guarantees as the trust dial lambda moves (1 = perfect):")
print("  lambda | sell-all-at-once: consistency robustness | sell-gradually: consistency robustness")
for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
    e1, g1 = sun_max_search_tradeoff(theta, lam)
    e2, g2 = sun_one_way_tradeoff(theta, lam)
    print(f"  {lam:6.2f} | {e1:28.3f} {g1:10.3f} | {e2:26.3f} {g2:10.3f}")

lam = 0.5
P = 180_000.0
print(f"\nForecast P = ${P:,.0f}, lambda = {lam}. Price rises to the peak shown, then crashes to ${L:,.0f}:")
print("  true peak   | sell-all-at-once ratio | sell-gradually ratio")
for peak in [P, P * 0.999, 150_000.0, 100_000.0, U]:
    inst = rise_then_crash(L, U, peak, n_rise=2000)
    r1 = run(SunMaxSearch(lam), inst, prediction=P).ratio
    r2 = run(SunOneWay(lam), inst, prediction=P).ratio
    print(f"  ${peak:>10,.0f} | {r1:22.3f} | {r2:20.3f}")

e2, g2 = sun_one_way_tradeoff(theta, lam)
exact = run(SunOneWay(lam), rise_then_crash(L, U, U, n_rise=2000), prediction=U).ratio
near = run(SunOneWay(lam), rise_then_crash(L, U, U * 0.9999, n_rise=2000), prediction=U).ratio
print(f"\nBrittleness (Angelopoulos et al. 2024): forecast P = ${U:,.0f}, lambda = {lam}")
print(f"  peak exactly at P       -> ratio {exact:.3f}  (guarantee {e2:.3f})")
print(f"  peak 0.01% below P      -> ratio {near:.3f}  (robustness bound {g2:.3f})")
