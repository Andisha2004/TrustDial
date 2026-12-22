"""Measure how real BTC and ETH weeks move, so the website can simulate look-alike weeks.

    python examples/calibrate_site_weeks.py --dest data/binance

The website stores no market prices (see the README's data policy). Instead its
Playground simulates weeks with the same 5-minute volatility as real weeks, and sets
the price range and forecast exactly as the benchmark does (trailing 4-week range with
a 10% margin; forecast = last week's high). This script reads the locally downloaded
Binance data and writes only summary numbers to site/data/crypto_weeks.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines, rolling_windows

ROOT = Path(__file__).resolve().parents[1]
W = 288 * 7          # one week of 5-minute prices
LOOKBACK, MARGIN = 4, 0.10   # as in examples/week5_benchmark.py

ap = argparse.ArgumentParser()
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
args = ap.parse_args()

out = {"source": f"Binance spot 5-minute closes, {args.start} to {args.end}, weekly windows as in examples/week5_benchmark.py",
       "window": W, "lookback_weeks": LOOKBACK, "margin": MARGIN, "assets": {}}
for sym, name in (("BTCUSDT", "Bitcoin"), ("ETHUSDT", "Ethereum")):
    prices = load_klines(download_klines(sym, "5m", args.start, args.end, args.dest)).close
    weeks = list(rolling_windows(prices, W, bounds="trailing", lookback=LOOKBACK, margin=MARGIN))
    sig = np.array([np.std(np.diff(np.log(w.prices))) for w in weeks])
    theta = np.array([w.U / w.L for w in weeks])
    q = lambda a, p: float(round(np.percentile(a, p), 6))  # noqa: E731
    out["assets"][sym] = {"name": name, "weeks": len(weeks),
                          "sigma_5min": {"calm": q(sig, 25), "typical": q(sig, 50), "wild": q(sig, 90)},
                          "theta_median": q(theta, 50),
                          "in_range_share": float(round(np.mean([w.in_range() for w in weeks]), 4))}
    print(sym, out["assets"][sym])
(ROOT / "site" / "data" / "crypto_weeks.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote site/data/crypto_weeks.json")
