"""Portfolio part B: RAM on a daily basket of Binance coins, year by year.

    pip install -e ".[ml]"
    python examples/portfolio_b_benchmark.py --dest data/binance

Eight coins that traded on Binance spot for the whole period, daily closes,
Jan 2021 to Nov 2025. Each calendar year starts again from wealth 1. The ML
ranking (gradient-boosted trees, walk-forward, past days only) is computed once
over the whole series, so its first 120 days fall back to 7-day momentum; the
2021 row therefore starts on 1 May 2021.

No trading fees in the main column, as in the paper. Turnover (the share of
wealth that changes hands per day) and wealth after fees are reported alongside.
Fees follow the 2026 paper's model (trustdial.portfolio_frontier.with_costs):
Binance's standard 0.1% spot fee is paid on the sell side *and* the buy side of
every rebalance, so each period keeps 1 - 0.2% x turnover. (Before part C this
script charged only one side; that halved the fee cost.) Only summary
numbers go to results/; no raw market data.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines
from trustdial.portfolio_frontier import with_costs
from trustdial.portfolio import (
    best_asset_in_hindsight, best_switching_in_hindsight, buy_and_hold, consistency_floor,
    constant_rebalanced, gbm_rankings, geometric_mean_benchmark, momentum_rankings,
    perfect_rankings, ram, ranking_accuracy, relatives_from_closes, trust_split, trust_split_floor,
)

COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT"]

ap = argparse.ArgumentParser()
ap.add_argument("--symbols", nargs="+", default=COINS)
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--out", default="results")
ap.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 0.75])
ap.add_argument("--random-draws", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fee", type=float, default=0.001, help="fee on each sale and each purchase, for the after-fees column (0.1%%)")
args = ap.parse_args()


def after_fees(run, x, fee):
    """Wealth after paying ``fee`` on every sale and every purchase (the paper's Phi)."""
    return float(with_costs(run, x, fee, fee)[-1])


def turnover(x, run):
    """Mean share of wealth traded per period: half the L1 distance between the
    weights held and the weights the previous period drifted into."""
    drifted = run.weights[:-1] * x[:-1]
    drifted /= drifted.sum(axis=1, keepdims=True)
    return float(0.5 * np.abs(run.weights[1:] - drifted).sum(axis=1).mean()) if len(x) > 1 else 0.0


# --- aligned daily closes
series = {}
for sym in args.symbols:
    k = load_klines(download_klines(sym, "1d", args.start, args.end, args.dest))
    series[sym] = dict(zip(k.open_time.astype("datetime64[D]"), k.close))
days = sorted(set.intersection(*(set(s) for s in series.values())))
closes = np.array([[series[s][d] for s in args.symbols] for d in days])
days = np.array(days)
x = relatives_from_closes(closes)          # x[i]: from close of days[i] to close of days[i+1]
period_day = days[1:]                      # the day each relative ends on
print(f"{len(args.symbols)} coins, {len(days)} common days ({days[0]} to {days[-1]}), "
      f"missing days: {int((days[-1] - days[0]).astype(int) + 1 - len(days))}")

MIN_TRAIN = 120
rank_ml = gbm_rankings(x, train_window=365, refit_every=30, min_train=MIN_TRAIN, random_state=args.seed)
rank_mom = momentum_rankings(x, 7)
rng = np.random.default_rng(args.seed)

rows = []
years = sorted({int(str(d)[:4]) for d in period_day})
for yr in years:
    idx = np.where((period_day >= np.datetime64(f"{yr}-01-01")) & (period_day < np.datetime64(f"{yr + 1}-01-01")))[0]
    idx = idx[idx >= MIN_TRAIN]
    if len(idx) < 30:
        continue
    xs = x[idx]
    gm = geometric_mean_benchmark(xs)
    rand = np.array([ram(xs, np.array([rng.permutation(xs.shape[1]) for _ in idx])).final
                     for _ in range(args.random_draws)])
    r_ml = ram(xs, rank_ml[idx])
    base = dict(year=yr, start=str(period_day[idx[0]]), end=str(period_day[idx[-1]]), days=len(idx))

    def add(rule, wealth, floor=None, turn=None, run=None, **extra):
        if run is not None:
            extra["after_fees"] = after_fees(run, xs, args.fee)
        rows.append(dict(base, rule=rule, wealth=wealth, floor=floor,
                         floor_ok=None if floor is None else bool(wealth >= floor * (1 - 1e-9)),
                         turnover=turn, **extra))

    acc_ml, acc_mom = ranking_accuracy(xs, rank_ml[idx]), ranking_accuracy(xs, rank_mom[idx])
    add("geometric-mean floor", gm)
    bah = buy_and_hold(xs)
    add("buy-and-hold", bah.final, turn=0.0, run=bah)
    ucrp = constant_rebalanced(xs)
    add("rebalance-equal", ucrp.final, turn=turnover(xs, ucrp), run=ucrp)
    add("best coin (hindsight)", best_asset_in_hindsight(xs))
    add("RAM + random ranking (median)", float(np.median(rand)), gm, worst=float(rand.min()),
        worst_ok=bool(rand.min() >= gm * (1 - 1e-9)))
    r_mom = ram(xs, rank_mom[idx])
    add("RAM + momentum-7", r_mom.final, gm, turnover(xs, r_mom), r_mom,
        top_hit=acc_mom["top_hit"], spearman=acc_mom["spearman"])
    add("RAM + ML ranking", r_ml.final, gm, turnover(xs, r_ml), r_ml,
        top_hit=acc_ml["top_hit"], spearman=acc_ml["spearman"])
    for lam in args.lams:
        t = trust_split(xs, rank_ml[idx], lam)
        add(f"dial lam={lam:g}: BAH + RAM(ML)", t.final, trust_split_floor(xs, lam), turnover(xs, t), t)
    p = ram(xs, perfect_rankings(xs))
    add("RAM + perfect ranking (oracle)", p.final, consistency_floor(xs), turnover(xs, p), p)
    add("OPT: best coin each day", best_switching_in_hindsight(xs))

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
keys = ["year", "start", "end", "days", "rule", "wealth", "floor", "floor_ok", "worst", "worst_ok",
        "turnover", "after_fees", "top_hit", "spearman"]
with open(out / "portfolio_b.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

for yr in sorted({r["year"] for r in rows}):
    print(f"\n{yr}")
    for r in (r for r in rows if r["year"] == yr):
        extra = "" if r["floor_ok"] is None else f"  floor {r['floor']:.4g} {'ok' if r['floor_ok'] else 'BROKEN'}"
        if "spearman" in r:
            extra += f"  top-pick hit {r['top_hit']:.1%}  rank corr {r['spearman']:+.3f}"
        if r.get("turnover") is not None:
            extra += f"  turnover {r['turnover']:.1%}/day"
        if "after_fees" in r:
            extra += f"  after {args.fee:.1%} fees per side {r['after_fees']:.4g}"
        print(f"  {r['rule']:34s} {r['wealth']:10.4g}{extra}")
broken = [r for r in rows if r["floor_ok"] is False or r.get("worst_ok") is False]
print(f"\nfloor violations: {len(broken)}; wrote {out}/portfolio_b.csv ({len(rows)} rows)")
