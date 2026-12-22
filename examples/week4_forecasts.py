"""Week 4: download Binance BTC/USDT 5-minute prices and score peak forecasts.

Run on your own computer (the data stays local, in data/ which git ignores):

    pip install -e ".[ml]"
    python examples/week4_forecasts.py --start 2021-01 --end 2025-12

It cuts the series into one-week instances, forecasts each week's maximum
with (a) last week's max (Sun et al. 2021) and (b) a walk-forward gradient-
boosted model, and prints forecast errors. Over-prediction rate matters most:
over-predicting is what makes follow-the-forecast hold out and get crashed.
"""

import argparse

import numpy as np

from trustdial import download_klines, load_klines, rolling_windows
from trustdial.predictors import GBMPeakForecaster, LastWindowMax, forecast_errors, walk_forward_forecasts

ap = argparse.ArgumentParser()
ap.add_argument("--symbol", default="BTCUSDT")
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-12")
ap.add_argument("--dest", default="data/binance")
args = ap.parse_args()

paths = download_klines(args.symbol, "5m", args.start, args.end, args.dest)
k = load_klines(paths)
print(f"{len(k):,} five-minute candles, {k.open_time[0]} to {k.open_time[-1]}, "
      f"{k.gaps(np.timedelta64(5, 'm')):,} missing")

W = 288 * 7  # one week of 5-minute bars
prices = k.close
weeks = list(rolling_windows(prices, W))
lwm = [LastWindowMax().predict(prices, w.start, W) if w.start >= W else None for w in weeks]
gbm = walk_forward_forecasts(prices, weeks, lambda: GBMPeakForecaster(), W, train_stride=288, min_train=52, retrain_every=4)
gbm_q = walk_forward_forecasts(prices, weeks, lambda: GBMPeakForecaster(quantile=0.3), W, train_stride=288, min_train=52, retrain_every=4)

common = [i for i in range(len(weeks)) if lwm[i] is not None and gbm[i] is not None]
sub = [weeks[i] for i in common]
print(f"\n{len(sub)} weeks scored (same weeks for every forecaster)")
print("forecaster          MAPE   median   bias    over-predicts")
for name, f in [("last-week max", lwm), ("GBM (mean)", gbm), ("GBM (30% quantile)", gbm_q)]:
    e = forecast_errors(sub, [f[i] for i in common])
    print(f"{name:18s} {e['mape']:6.2%}  {e['median_ape']:6.2%}  {e['bias']:+6.2%}   {e['over_rate']:6.1%}")
