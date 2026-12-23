"""Build site/data/results_conversion.json, the data of the website's Results page (selling rules).

    python examples/build_results_data.py --rows <dir>/benchmark_rows.csv --rows-sun <dir>/benchmark_rows.csv

The page shows the BTC and ETH benchmark (results/benchmark_summary.csv, and the rerun with Sun et al.'s crash
test, results/benchmark_summary_sun_crash.csv) and the λ study (results/lambda_study.csv). The summaries give each
rule's mean, average share of the best price, 95th percentile and worst ratio over all 243 weeks. The page also shows them over the weeks that
stayed inside their trailing range, where the proofs apply, and the spread of the weekly ratios. Those come from
the per-week files that examples/week5_benchmark.py writes next to the summary (git-ignored, as they are large):

    python examples/week5_benchmark.py --out <dir>
    python examples/week5_benchmark.py --out <dir2> --crash-tail 0 --crash 0 0.15 0.3 0.45

Only statistics go into the JSON, never prices. They are derived from Binance Vision data, so the page credits
Binance Vision and they are shared under CC BY-NC-SA 4.0 (see results/DATA_LICENSE.md).
tests/test_site_results.py checks the JSON against the committed summaries and tables.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "site" / "data" / "results_conversion.json"
SUMMARIES = {"ours": RESULTS / "benchmark_summary.csv", "sun": RESULTS / "benchmark_summary_sun_crash.csv"}
QUANTILES = (5, 25, 50, 75, 95)


def _r(x) -> float:
    return float(round(float(x), 6))


def _stats(x: np.ndarray) -> dict:
    """The same statistics as trustdial.benchmark.summarize, plus the quantiles drawn as a box."""
    return {"n": int(len(x)), "mean": _r(x.mean()), "mean_share": _r((1 / x).mean()), "p95": _r(np.percentile(x, 95)), "worst": _r(x.max()),
            "q": [_r(np.percentile(x, p)) for p in QUANTILES]}


def conversion(rows_paths: dict) -> dict:
    tests = {}
    for test, summary in SUMMARIES.items():
        summ = list(csv.DictReader(summary.open()))
        rows = pd.read_csv(rows_paths[test])
        entries = []
        for s in summ:
            g = rows[(rows.asset == s["asset"]) & (rows.forecaster == s["forecaster"]) &
                     (rows.crash_prob == float(s["crash_prob"])) & (rows.rule == s["rule"])]
            x = g.ratio.to_numpy()
            if len(x) != int(s["n"]) or not np.isclose(x.mean(), float(s["mean"]), rtol=0, atol=1e-12):
                raise ValueError(f"{rows_paths[test]} does not match {summary.name} for {s}")
            entries.append({"asset": s["asset"], "forecaster": s["forecaster"], "crash": float(s["crash_prob"]),
                            "rule": s["rule"], "family": s["family"],
                            "all": {**_stats(x), "violations": int(s["bound_violations"])},
                            "in_range": _stats(g[g.in_range].ratio.to_numpy())})
        tests[test] = entries
    return tests


def lambda_study() -> list:
    out = []
    for s in csv.DictReader((RESULTS / "lambda_study.csv").open()):
        out.append({"asset": s["asset"], "forecaster": s["forecaster"], "crash": float(s["crash_prob"]),
                    "family": s["family"], "method": s["method"], "weeks": int(s["weeks"]),
                    "mean": _r(s["mean"]), "mean_share": _r(s["mean_share"]), "p95": _r(s["p95"]), "worst": _r(s["worst"]),
                    "mean_lambda": _r(s["mean_lambda"]), "regret": _r(s["regret"]),
                    "regret_bound": _r(s["regret_bound"])})
    return out


def build(rows: Path, rows_sun: Path) -> dict:
    return {"source": "results/benchmark_summary.csv, results/benchmark_summary_sun_crash.csv, "
                      "results/lambda_study.csv and the per-week rows behind them",
            "credit": "Statistics derived from Binance Vision data (data.binance.vision), CC BY-NC-SA 4.0",
            "quantiles": list(QUANTILES),
            "benchmark": conversion({"ours": rows, "sun": rows_sun}),
            "lambda_study": lambda_study()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True, help="benchmark_rows.csv of the main run")
    ap.add_argument("--rows-sun", type=Path, required=True, help="benchmark_rows.csv of the run with Sun et al.'s crash")
    a = ap.parse_args()
    OUT.write_text(json.dumps(build(a.rows, a.rows_sun), separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
