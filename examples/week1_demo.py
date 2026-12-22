"""Week 1 demo: classic guarantees vs trusting a forecast.

Run:  python examples/week1_demo.py
"""

import numpy as np

from trustdial import (
    TWAP, FollowForecast, OneWayThreshold, ReservationPrice,
    gbm_path, inject_crash, max_search_ratio, one_way_trading_ratio, previous_window_max,
    rise_then_crash, rolling_windows, run,
)

# 1) The motivating failure: forecast 0.1% too high, price peaks, then crashes.
L, U = 50_000.0, 200_000.0
week = rise_then_crash(L, U, peak=U, n_rise=200)
print(f"theta = {U / L:g}: proven worst cases sqrt(theta) = {max_search_ratio(U / L):.3f}, "
      f"alpha* = {one_way_trading_ratio(U / L):.3f}\n")
print("Rise to $200k, then crash to $50k (ratio = best price / your average sale price):")
for name, alg, P in [
    ("follow-forecast, exact forecast", FollowForecast(), U),
    ("follow-forecast, forecast +0.1%", FollowForecast(), U * 1.001),
    ("reservation sqrt(LU)", ReservationPrice(), None),
    ("one-way threshold", OneWayThreshold(), None),
    ("TWAP", TWAP(), None),
]:
    print(f"  {name:34s} ratio = {run(alg, week, prediction=P).ratio:.3f}")

# 2) Synthetic weeks with crash injection, forecast = previous week's max (as in Sun et al.).
rng = np.random.default_rng(7)
prices = gbm_path(2016 * 60, 100_000, 0.002, rng)
weeks = [inject_crash(w, 0.2, rng) for w in rolling_windows(prices, 2016)]
rows = {"follow-forecast": [], "reservation sqrt(LU)": [], "one-way threshold": [], "TWAP": []}
for w, P in previous_window_max(weeks):
    if P is None:
        continue
    P = float(np.clip(P, w.L, w.U))
    rows["follow-forecast"].append(run(FollowForecast(), w, P).ratio)
    rows["reservation sqrt(LU)"].append(run(ReservationPrice(), w).ratio)
    rows["one-way threshold"].append(run(OneWayThreshold(), w).ratio)
    rows["TWAP"].append(run(TWAP(), w).ratio)
print(f"\n{len(rows['TWAP'])} synthetic weeks, 20% crash probability (synthetic data, not a result):")
for k, v in rows.items():
    v = np.asarray(v)
    print(f"  {k:22s} mean {v.mean():.4f}   95th pct {np.percentile(v, 95):.4f}   worst {v.max():.4f}")
