"""Week 6: does the benchmark change with the random seed, or in markets beyond crypto?

    pip install -e ".[ml]"
    python examples/week6_markets_seeds.py --rows data/week6

**Seeds.** The benchmark has one random choice: which weeks end in a crash. (The boosted-trees forecast has a
seed too, but changes nothing: see ``--check-forecast-seed``.) Each week's score with and without a crash is
computed once, and then 1,000 seeds draw which weeks crash, with exactly the draw that ``run_benchmark`` makes.

**Markets.** The same rules, forecasts, range rule and crash test, with nothing re-tuned, on two kinds of data:

* weekly windows of 5-minute prices, as in Week 5a, from Binance Vision: Bitcoin and Ethereum again, gold (PAXG, a
  token backed by gold), the euro (EUR/USDT) and seven large US companies (futures that follow the share price;
  they only started in 2026, so their history is short);
* windows of 21 trading days of daily prices from US government sources: crude oil and natural gas (Energy
  Information Administration), the British pound and the Japanese yen (Federal Reserve H.10). Daily Bitcoin is run
  the same way, so that the effect of the slower window can be told apart from the effect of the market.

The government series are read from the public-domain copies at github.com/datasets, pinned to one commit.
Raw prices go to a git-ignored folder; results/ gets statistics only (see results/DATA_LICENSE.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from trustdial import download_klines, load_klines, rolling_windows
from trustdial.benchmark import Row, default_rules, rows_as_dicts, run_benchmark, write_csv
from trustdial.predictors import GBMPeakForecaster, LastWindowMax, walk_forward_forecasts

ROOT = Path(__file__).resolve().parents[1]
WEEK, MONTH = 288 * 7, 21  # prices per window: 5-minute bars in a week, trading days in a month
CRASHES = (0.1, 0.3)
SITE_JSON = ROOT / "site" / "data" / "results_markets.json"

_GH = "https://raw.githubusercontent.com/datasets"
OFFICIAL = {
    "oil": f"{_GH}/oil-prices/6e71de2e8d9ed73e3f80bd49fff6f05d6fe4abc1/data/wti-daily.csv",
    "gas": f"{_GH}/natural-gas/2f67d1b944f7afc4aa1202967f3b65c6416ca115/data/daily.csv",
    "fx": f"{_GH}/exchange-rates/9bb4add88addb6ed765a194bd59c47a5db37f0b0/data/daily.csv",
}


@dataclass(frozen=True)
class Series:
    market: str  # the row it is reported in (several companies share one)
    symbol: str
    source: str  # "binance" or a key of OFFICIAL
    start: str = ""
    end: str = ""
    interval: str = "5m"
    venue: str = "spot"
    country: str = ""

    @property
    def window(self) -> int:
        return WEEK if self.interval == "5m" else MONTH


SERIES = [
    Series("Bitcoin", "BTCUSDT", "binance", "2021-01", "2025-11"),
    Series("Ethereum", "ETHUSDT", "binance", "2021-01", "2025-11"),
    Series("Gold", "PAXGUSDT", "binance", "2021-01", "2025-11"),
    Series("Euro", "EURUSDT", "binance", "2021-01", "2025-11"),
    *(Series("US companies", s + "USDT", "binance", "2026-01", "2026-11", venue="um")
      for s in ("AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA")),
    Series("Crude oil", "WTI", "oil", interval="1d"),
    Series("Natural gas", "HENRYHUB", "gas", interval="1d"),
    Series("British pound", "GBPUSD", "fx", interval="1d", country="United Kingdom"),
    Series("Japanese yen", "JPYUSD", "fx", interval="1d", country="Japan"),
    Series("Bitcoin (daily)", "BTCUSDT-1d", "binance", "2017-08", "2025-11", interval="1d"),
]


def parse_official(text: str, country: str = "") -> Tuple[List[str], np.ndarray]:
    """Dates and prices from a Date,...,value CSV. Blank days are skipped. So are days with a price of zero or less
    (US oil closed at -$36.98 on 20 April 2020): the model needs positive prices. Exchange rates come as currency
    per dollar and are turned into dollars per unit of the currency, the price a seller of the currency gets."""
    dates, prices = [], []
    for row in csv.reader(text.splitlines()[1:]):
        if (country and row[1] != country) or not row[-1].strip():
            continue
        v = float(row[-1])
        if v > 0:
            dates.append(row[0])
            prices.append(1 / v if country else v)
    order = np.argsort(dates, kind="stable")
    return [dates[i] for i in order], np.asarray(prices)[order]


def load_prices(s: Series, dest: Path) -> Tuple[str, str, np.ndarray]:
    """First date, last date and prices of a series, downloading what is missing."""
    if s.source == "binance":
        symbol = s.symbol.split("-")[0]
        k = load_klines(download_klines(symbol, s.interval, s.start, s.end, dest / s.venue, s.venue))
        return str(k.open_time[0])[:10], str(k.open_time[-1])[:10], k.close
    path = dest / "official" / f"{s.source}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(OFFICIAL[s.source]) as r:
            path.write_bytes(r.read())
    dates, prices = parse_official(path.read_text(), s.country)
    return dates[0], dates[-1], prices


def run_series(s: Series, dest: Path, forecast_seed: int = 0) -> Tuple[dict, List[Row]]:
    """Every rule on every window of one series, once with no crash and once with every window crashed."""
    first, last, prices = load_prices(s, dest)
    W = s.window
    weeks = list(rolling_windows(prices, W, bounds="trailing", lookback=4, margin=0.10))
    fc: Dict[str, Sequence[Optional[float]]] = {
        "last-week-max": [LastWindowMax().predict(prices, w.start, W) for w in weeks],
        "gbm-q0.3": walk_forward_forecasts(
            prices, weeks, lambda: GBMPeakForecaster(quantile=0.3, random_state=forecast_seed), W,
            train_stride=max(1, W // 7), min_train=52, retrain_every=4),
    }
    rows = run_benchmark(s.symbol, weeks, fc, default_rules(), crash_probs=(0.0, 1.0))
    used = {r.week for r in rows}
    info = {"market": s.market, "symbol": s.symbol, "source": s.source, "interval": s.interval, "window": W,
            "first_price": first, "last_price": last, "windows": len(used),
            "in_range": sum(weeks[k].in_range() for k in used),
            "median_theta": float(np.median([weeks[k].theta for k in used])),
            # how far the best price is above the first price: the most there is to gain by waiting
            "median_upside": float(np.median([weeks[k].opt / weeks[k].prices[0] - 1 for k in used]))}
    return info, rows


def crash_draw(n: int, prob: float, seed: int) -> np.ndarray:
    """Which of n weeks crash: the same draws as run_benchmark and inject_crash make with this seed."""
    return np.random.default_rng([seed, int(round(prob * 1e6))]).random(n) < prob


def share_stats(ratio: np.ndarray) -> dict:
    """Average, bad 1-in-20 and worst share of the best price. The average is of the weekly shares."""
    return {"mean_share": float(np.mean(1 / ratio)), "p95_share": float(1 / np.percentile(ratio, 95)),
            "worst_share": float(1 / ratio.max())}


def by_rule(rows: Sequence[Row]) -> Dict[Tuple[str, str], dict]:
    """Per (rule, forecaster): in-range flag, ratio without a crash and ratio with one, and the bound, by symbol."""
    out: Dict[Tuple[str, str], dict] = {}
    for r in rows:
        d = out.setdefault((r.rule, r.forecaster), {}).setdefault(r.asset, {0.0: [], 1.0: [], "ok": [], "bound": []})
        d[r.crash_prob].append(r.ratio)
        if r.crash_prob == 0.0:
            d["ok"].append(r.in_range)
            d["bound"].append(r.bound)
    return {k: {a: {n: np.asarray(v) for n, v in d.items()} for a, d in assets.items()} for k, assets in out.items()}


def scores(assets: dict, crash: float, seed: int, in_range: bool) -> np.ndarray:
    """All the window ratios of one rule in one market, with this seed's crashes."""
    out = []
    for d in assets.values():
        hit = crash_draw(len(d["ok"]), crash, seed)
        x = np.where(hit, d[1.0], d[0.0])
        out.append(x[d["ok"]] if in_range else x)
    return np.concatenate(out)


def violations(assets: dict) -> int:
    """In-range windows, crashed or not, where a rule did worse than its proven bound."""
    return int(sum(np.sum(d[c][d["ok"]] > d["bound"][d["ok"]] * (1 + 1e-9)) for d in assets.values() for c in (0.0, 1.0)))


def summaries(market: str, rows: Sequence[Row], seeds: int) -> List[dict]:
    """One line per rule, forecaster, crash level and set of windows: the statistics' spread over the seeds."""
    data = by_rule(rows)
    runs_of = lambda assets, crash, in_range: [share_stats(scores(assets, crash, k, in_range))
                                               for k in range(seeds if crash else 1)]
    follow = {(fc, c, w): runs_of(assets, c, w) for (rule, fc), assets in data.items() if rule == "follow-forecast"
              for c in (0.0, *CRASHES) for w in (True, False)}
    out = []
    for (rule, fc), assets in data.items():
        for crash in (0.0, *CRASHES):
            for in_range in (True, False):
                runs = runs_of(assets, crash, in_range)
                line = {"market": market, "rule": rule, "forecaster": fc, "crash_prob": crash,
                        "windows": "in_range" if in_range else "all",
                        "n": int(sum(d["ok"].sum() if in_range else len(d["ok"]) for d in assets.values())),
                        "seeds": len(runs), "bound_violations": violations(assets)}
                for stat in ("mean_share", "p95_share", "worst_share"):
                    x = np.array([r[stat] for r in runs])
                    line.update({f"{stat}_seed0": x[0], f"{stat}_median": np.median(x),
                                 f"{stat}_lo": np.percentile(x, 2.5), f"{stat}_hi": np.percentile(x, 97.5)})
                # share of the seeds in which this rule did better than following the same forecast blindly
                for stat in ("mean_share", "p95_share"):
                    line[f"{stat}_beats_follow"] = "" if fc == "-" else float(np.mean(
                        [r[stat] > f[stat] for r, f in zip(runs, follow[(fc, crash, in_range)])]))
                line = {k: float(round(v, 6)) if isinstance(v, float) else v for k, v in line.items()}
                out.append(line)
    return out


def site_data(lines: Sequence[dict], infos: Sequence[dict]) -> dict:
    """What the website shows: three rules per market, with the Results page's default choices (30% chance of a crash,
    boosted trees leaning low, λ = 0.5, windows inside their range)."""
    markets = []
    for m in dict.fromkeys(i["market"] for i in infos):
        mine = [i for i in infos if i["market"] == m]
        rules = {}
        for key, rule in SITE_RULES.items():
            e, calm = (next(x for x in lines if x["market"] == m and x["rule"] == rule and x["windows"] == "in_range"
                            and x["forecaster"] in ("-", "gbm-q0.3") and float(x["crash_prob"]) == c) for c in (0.3, 0.0))
            rules[key] = {name: [round(float(e[f"{stat}_{k}"]), 4) for k in ("median", "lo", "hi")]
                          for name, stat in (("average", "mean_share"), ("bad", "p95_share"), ("worst", "worst_share"))}
            rules[key]["calm"] = [round(float(calm[f"{stat}_median"]), 4) for stat in ("mean_share", "p95_share")]
        markets.append({"market": m, "daily": mine[0]["interval"] == "1d", "windows": int(e["n"]),
                        "from": min(i["first_price"] for i in mine)[:4], "to": max(i["last_price"] for i in mine)[:4],
                        "rules": rules})
    return {"source": "results/markets_seeds_summary.csv and results/markets_data.csv",
            "seeds": max(int(x["seeds"]) for x in lines), "markets": markets}


SITE_RULES = {"follow": "follow-forecast", "profile": "profile(lam=0.5)", "twap": "twap"}


def write_site() -> None:
    read = lambda name: list(csv.DictReader((ROOT / "results" / name).open()))
    SITE_JSON.write_text(json.dumps(site_data(read("markets_seeds_summary.csv"), read("markets_data.csv")),
                                    separators=(",", ":")) + "\n")
    print(f"wrote {SITE_JSON}")


def _job(a):
    return run_series(*a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "data" / "week6", help="git-ignored folder for raw prices")
    ap.add_argument("--rows", type=Path, help="folder for the per-window rows (large, git-ignored)")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--check-forecast-seed", action="store_true",
                    help="only check that the forecast is the same for five training seeds")
    ap.add_argument("--site", action="store_true", help="only rebuild the website's data file from results/")
    a = ap.parse_args()

    if a.site:
        return write_site()

    if a.check_forecast_seed:
        s = SERIES[0]
        first, _, prices = load_prices(s, a.dest)
        weeks = list(rolling_windows(prices, WEEK, bounds="trailing", lookback=4, margin=0.10))
        runs = [walk_forward_forecasts(prices, weeks, lambda k=k: GBMPeakForecaster(quantile=0.3, random_state=k), WEEK,
                                       train_stride=288, min_train=52, retrain_every=4) for k in range(5)]
        print("Bitcoin forecasts identical for training seeds 0-4:", all(r == runs[0] for r in runs))
        return

    with ProcessPoolExecutor(a.jobs) as pool:
        done = list(pool.map(_job, [(s, a.dest) for s in SERIES]))
    infos = [i for i, _ in done]
    markets: Dict[str, List[Row]] = {}
    for i, rows in done:
        markets.setdefault(i["market"], []).extend(rows)
    out = [line for m, rows in markets.items() for line in summaries(m, rows, a.seeds)]
    a.out.mkdir(parents=True, exist_ok=True)
    infos = [{k: round(v, 6) if isinstance(v, float) else v for k, v in i.items()} for i in infos]
    write_csv(a.out / "markets_data.csv", infos)
    write_csv(a.out / "markets_seeds_summary.csv", out)
    if a.out.resolve() == (ROOT / "results").resolve():
        write_site()
    if a.rows:
        a.rows.mkdir(parents=True, exist_ok=True)
        write_csv(a.rows / "markets_rows.csv", [d for _, rows in done for d in rows_as_dicts(rows)])
    print(f"{len(infos)} series, {len(markets)} markets, {len(out)} lines, "
          f"{sum(violations(v) for rows in markets.values() for v in by_rule(rows).values())} broken guarantees")


if __name__ == "__main__":
    main()
