"""Week 5a: benchmark every rule x forecaster x crash level on real weekly windows.

    pip install -e ".[ml]"
    python examples/week5_benchmark.py --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11

A crash drops the last 10% of each crashed week to L (``--crash-tail``). Sun et al.
(2021) drop only the last price; ``--crash-tail 0 --crash 0 0.15 0.3 0.45`` runs
their exact version.

Weekly instances use 5-minute closes. [L, U] comes from the previous 4 weeks,
widened by 10% (realistic: known in advance, but it can be broken). Results go to
results/ as CSV (summary statistics only; no raw market data).
"""

import argparse
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines, rolling_windows
from trustdial.benchmark import default_rules, rows_as_dicts, run_benchmark, summarize, write_csv
from trustdial.predictors import GBMPeakForecaster, LastWindowMax, walk_forward_forecasts

ap = argparse.ArgumentParser()
ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--out", default="results")
ap.add_argument("--crash", nargs="+", type=float, default=[0.0, 0.1, 0.3])
ap.add_argument("--crash-tail", type=float, default=0.1,
                help="share of the week that crashes to L (0 = only the last price, as in Sun et al. 2021)")
ap.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 0.75])
ap.add_argument("--margin", type=float, default=0.10)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

W = 288 * 7
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
all_rows, all_summ = [], []
for sym in args.symbols:
    k = load_klines(download_klines(sym, "5m", args.start, args.end, args.dest))
    prices = k.close
    weeks = list(rolling_windows(prices, W, bounds="trailing", lookback=4, margin=args.margin))
    fc = {
        "last-week-max": [LastWindowMax().predict(prices, w.start, W) for w in weeks],
        "gbm": walk_forward_forecasts(prices, weeks, lambda: GBMPeakForecaster(), W,
                                      train_stride=288, min_train=52, retrain_every=4),
        "gbm-q0.3": walk_forward_forecasts(prices, weeks, lambda: GBMPeakForecaster(quantile=0.3), W,
                                           train_stride=288, min_train=52, retrain_every=4),
    }
    rows = run_benchmark(sym, weeks, fc, default_rules(args.lams), crash_probs=args.crash,
                        crash_tail_frac=args.crash_tail, seed=args.seed)
    summ = summarize(rows)
    print(f"{sym}: {len({r.week for r in rows})} weeks, "
          f"{np.mean([w.in_range() for w in weeks]):.0%} of weeks inside their trailing [L, U]")
    all_rows += rows_as_dicts(rows)
    all_summ += summ

write_csv(out / "benchmark_rows.csv", all_rows)
write_csv(out / "benchmark_summary.csv", all_summ)
print(f"wrote {out}/benchmark_summary.csv ({len(all_summ)} lines) and benchmark_rows.csv ({len(all_rows)} lines)")
