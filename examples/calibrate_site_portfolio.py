"""Measure the daily behaviour of the 8-coin basket for the website's portfolio playground.

    python examples/calibrate_site_portfolio.py --dest data/binance

The playground simulates a year of daily prices for eight coins, so it needs no price data. To make the simulated
years behave like real ones, this script measures, from the same daily Binance closes as portfolio part B
(examples/portfolio_b_benchmark.py), each coin's mean and standard deviation of daily log returns and the
correlations between coins, and writes them to site/data/portfolio_market.json. Only these statistics are saved,
never prices. They are derived from Binance Vision data, so the page credits Binance Vision (CC BY-NC-SA 4.0).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines

COINS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT"]
OUT = Path(__file__).resolve().parents[1] / "site" / "data" / "portfolio_market.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", default="data/binance")
    ap.add_argument("--start", default="2021-01")
    ap.add_argument("--end", default="2025-11")
    a = ap.parse_args()
    series = {}
    for sym in COINS:
        k = load_klines(download_klines(sym, "1d", a.start, a.end, a.dest))
        series[sym] = dict(zip(k.open_time.astype("datetime64[D]"), k.close))   # as in portfolio_b_benchmark.py
    common = sorted(set.intersection(*(set(s) for s in series.values())))
    closes = np.array([[series[s][d] for s in COINS] for d in common])
    r = np.diff(np.log(closes), axis=0)
    out = {"coins": [c.replace("USDT", "") for c in COINS], "days": int(len(r)),
           "period": f"{a.start} to {a.end}, daily closes",
           "mean": [round(float(v), 6) for v in r.mean(axis=0)],
           "sd": [round(float(v), 6) for v in r.std(axis=0, ddof=1)],
           "corr": [[round(float(v), 4) for v in row] for row in np.corrcoef(r.T)],
           "credit": "Statistics derived from Binance Vision data (data.binance.vision), CC BY-NC-SA 4.0"}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}: {len(r)} days; daily sd {min(out['sd']):.3f} to {max(out['sd']):.3f}")


if __name__ == "__main__":
    main()
