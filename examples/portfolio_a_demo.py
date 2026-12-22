"""Portfolio part A: RAM's two promises on a synthetic market.

RAM (Zhang, Zhao & Zomaya, NeurIPS 2025) splits money over several assets and,
each period, gives its biggest share to the asset a forecaster ranks first.
This script runs it with forecasts of every quality, from perfectly backwards
(p = 0) through random (p = 0.5) to perfect (p = 1), the paper's family D_p,
and prints the two floors it proves.

Run:  python examples/portfolio_a_demo.py
"""

import numpy as np

from trustdial.portfolio import (
    best_asset_in_hindsight, best_switching_in_hindsight, buy_and_hold, consistency_floor,
    constant_rebalanced, geometric_mean_benchmark, noisy_rankings, ram,
)

rng = np.random.default_rng(7)
n, m = 250, 5                                  # about one year of daily returns, 5 assets
x = np.exp(rng.normal(0.0003, 0.02, size=(n, m)))

gm = geometric_mean_benchmark(x)
print(f"{m} assets, {n} periods.  Final wealth from 1:\n")
print(f"  robustness floor (geometric mean)  {gm:12.4g}")
print(f"  buy and hold, equal                {buy_and_hold(x).final:12.4g}")
print(f"  rebalance to equal every period    {constant_rebalanced(x).final:12.4g}")
print(f"  best single asset in hindsight     {best_asset_in_hindsight(x):12.4g}")
print(f"  consistency floor (OPT / m)        {consistency_floor(x):12.4g}")
print(f"  OPT: best asset every period       {best_switching_in_hindsight(x):12.4g}\n")

print("RAM with forecast quality p (median of 200 draws, and the worst):")
for p in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
    w = np.array([ram(x, noisy_rankings(x, p, rng)).final for _ in range(200)])
    ok = "ok" if w.min() >= gm * (1 - 1e-9) else "BROKEN"
    print(f"  p = {p:4.2f}   median {np.median(w):12.4g}   worst {w.min():12.4g}   worst >= floor: {ok}")
