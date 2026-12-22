"""Portfolio part C: the optimal safe rules (MOP, POP) on 8 Binance coins, year by year.

    pip install -e ".[ml]"
    python examples/portfolio_c_benchmark.py --dest data/binance

Same coins, days and walk-forward ML forecaster as part B. MOP and POP use the
forecast's *sizes* (predicted next-day return); RAM uses only its order.
Fees: Binance's standard 0.1% on each sale and each purchase (k_s = k_b = 0.001),
charged with the 2026 paper's model. POP plans for them; for the other rules
they are charged after the fact on the trades each rule makes, as in the paper.
Only summary numbers go to results/.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines
from trustdial.portfolio import (
    best_switching_in_hindsight, buy_and_hold, constant_rebalanced, gbm_forecasts,
    geometric_mean_benchmark, momentum_forecasts, perfect_rankings, ram, rankings_from_forecasts,
    relatives_from_closes,
)
from trustdial.portfolio_frontier import consistency_lower_bound, gm_path, mop_gm, pop_gm, with_costs

COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT"]

ap = argparse.ArgumentParser()
ap.add_argument("--symbols", nargs="+", default=COINS)
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--out", default="results")
ap.add_argument("--fee", type=float, default=0.001, help="fee on each sale and each purchase")
ap.add_argument("--random-draws", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def turnover(x, w):
    d = w[:-1] * x[:-1]
    d /= d.sum(axis=1, keepdims=True)
    return float(0.5 * np.abs(w[1:] - d).sum(axis=1).mean()) if len(x) > 1 else 0.0


series = {}
for sym in args.symbols:
    k = load_klines(download_klines(sym, "1d", args.start, args.end, args.dest))
    series[sym] = dict(zip(k.open_time.astype("datetime64[D]"), k.close))
days = np.array(sorted(set.intersection(*(set(s) for s in series.values()))))
closes = np.array([[series[s][d] for s in args.symbols] for d in days])
x = relatives_from_closes(closes)
period_day = days[1:]
print(f"{len(args.symbols)} coins, {len(days)} common days ({days[0]} to {days[-1]})")

MIN_TRAIN = 120
f_ml = gbm_forecasts(x, train_window=365, refit_every=30, min_train=MIN_TRAIN, random_state=args.seed)
f_mom = momentum_forecasts(x, 7)
y_ml, y_mom = np.exp(f_ml), np.exp(f_mom)            # predicted gross returns
rng = np.random.default_rng(args.seed)
fee = args.fee

rows = []
for yr in sorted({int(str(d)[:4]) for d in period_day}):
    idx = np.where((period_day >= np.datetime64(f"{yr}-01-01")) & (period_day < np.datetime64(f"{yr + 1}-01-01")))[0]
    idx = idx[idx >= MIN_TRAIN]
    if len(idx) < 30:
        continue
    xs = x[idx]
    gm = gm_path(xs)
    base = dict(year=yr, start=str(period_day[idx[0]]), end=str(period_day[idx[-1]]), days=len(idx))

    def add(rule, run=None, wealth=None, after=None, floor_path=None, plans_for_fees=False, **extra):
        r = dict(base, rule=rule, **extra)
        if run is not None:
            r["wealth"] = run.final
            r["turnover"] = turnover(xs, run.weights)
            r["after_fees"] = run.final if plans_for_fees else float(with_costs(run, xs, fee, fee)[-1])
            if floor_path is not None:  # every prefix; for POP this is after fees
                r["floor_ok"] = bool(np.all(run.wealth >= floor_path * (1 - 1e-9)))
        else:
            r["wealth"] = wealth
            r["after_fees"] = after
        rows.append(r)

    add("geometric-mean floor (GM)", wealth=float(gm[-1]), after=float(gm[-1]))
    add("buy-and-hold", buy_and_hold(xs))
    add("rebalance-equal", constant_rebalanced(xs))
    add("RAM + ML", ram(xs, rankings_from_forecasts(f_ml[idx])), floor_path=gm)
    add("MOP + ML", mop_gm(xs, y_ml[idx]), floor_path=gm)
    add("MOP + momentum-7", mop_gm(xs, y_mom[idx]), floor_path=gm)
    rand = [mop_gm(xs, rng.uniform(0.9, 1.1, xs.shape)).final for _ in range(args.random_draws)]
    add("MOP + random forecast (median)", wealth=float(np.median(rand)), after=None,
        worst=float(np.min(rand)), worst_ok=bool(np.min(rand) >= gm[-1] * (1 - 1e-9)))
    pop = pop_gm(xs, y_ml[idx], fee, fee)
    add("POP + ML (plans for fees)", pop, floor_path=gm, plans_for_fees=True)
    add("RAM + perfect (oracle)", ram(xs, perfect_rankings(xs)), floor_path=gm)
    mop_star = mop_gm(xs, xs)
    add("MOP + perfect (oracle)", mop_star, floor_path=gm,
        bound=consistency_lower_bound(xs), bound_ok=bool(mop_star.final >= consistency_lower_bound(xs) * (1 - 1e-9)))
    add("POP + perfect (oracle, plans for fees)", pop_gm(xs, xs, fee, fee), floor_path=gm, plans_for_fees=True)
    add("OPT: best coin each day", wealth=best_switching_in_hindsight(xs), after=None)
    print(f"{yr}: done")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
keys = ["year", "start", "end", "days", "rule", "wealth", "after_fees", "turnover", "floor_ok",
        "worst", "worst_ok", "bound", "bound_ok"]
with open(out / "portfolio_c.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
bad = [r for r in rows if r.get("floor_ok") is False or r.get("worst_ok") is False or r.get("bound_ok") is False]
print(f"guarantee violations: {len(bad)}; wrote {out}/portfolio_c.csv ({len(rows)} rows)")
