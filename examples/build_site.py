"""Build the data files of the website in site/ from the library and the saved results.

    python examples/build_site.py

The website itself is static (plain HTML, CSS and JavaScript). Every number it shows
comes from a file in site/data/ or is computed in the browser by the Playground, and
this script writes those files: the Home page's example is computed with the trustdial
package, and its findings are read from results/*.csv. It also copies the package to
site/py/trustdial/ for the Playground. tests/test_site.py fails if any of this is out of
date. (site/data/crypto_weeks.json is written by examples/calibrate_site_weeks.py,
which needs the downloaded market data.)
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from trustdial import FollowForecast, Instance, OneWayThreshold, SunOneWay, rise_then_crash, run, sun_one_way_tradeoff

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
PKG_SRC, PKG_DST = ROOT / "src" / "trustdial", ROOT / "site" / "py" / "trustdial"

# Home page example: sell 1 BTC in a week; prices stay between $50k and $200k; the forecast says $150k.
L, U, P = 50.0, 200.0, 150.0
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PEAKS = np.round(np.arange(L, U + 1e-9, 2.5), 6)  # where the week's real peak lands, $2.5k apart (includes P)
N_RISE = 300


def _rules(lam: float):
    """The three rules of the Home page, and whether each one is given the forecast."""
    return {"follow": (FollowForecast(), True), "ignore": (OneWayThreshold(), False), "dial": (SunOneWay(lam), True)}


def _r(x: float) -> float:
    return float(round(x, 6))


def home_example() -> dict:
    out = {"L": L, "U": U, "P": P, "lambdas": list(LAMBDAS), "peaks": PEAKS.tolist(),
           "path_model": f"rise_then_crash(L, U, peak, n_rise={N_RISE}): the price climbs from L to the peak, then crashes to L",
           "levels": [], "by_lambda": []}
    levels = np.geomspace(L, U, 160)
    out["levels"] = [_r(v) for v in levels]
    curve_inst = Instance(np.r_[levels, L], L, U)  # a rising price; the final drop only forces out what is left
    for lam in LAMBDAS:
        consistency, robustness = sun_one_way_tradeoff(U / L, lam)
        entry = {"lambda": lam, "consistency": _r(consistency), "robustness": _r(robustness), "ratios": {}, "curves": {}}
        for name, (alg, uses) in _rules(lam).items():
            pred = P if uses else None
            entry["ratios"][name] = [_r(run(alg, rise_then_crash(L, U, float(pk), n_rise=N_RISE), prediction=pred).ratio)
                                     for pk in PEAKS]
            ex = run(alg, curve_inst, prediction=pred)
            entry["curves"][name] = [_r(v) for v in np.minimum(np.cumsum(ex.sold[:-1]), 1.0)]
        out["by_lambda"].append(entry)
    return out


def _bench_row(path: Path, asset: str, forecaster: str, crash: str, rule: str) -> dict:
    with path.open() as f:
        rows = [r for r in csv.DictReader(f)
                if (r["asset"], r["forecaster"], r["crash_prob"], r["rule"]) == (asset, forecaster, crash, rule)]
    if len(rows) != 1:
        raise LookupError(f"expected one row for {asset}, {forecaster}, {crash}, {rule}; found {len(rows)}")
    return rows[0]


def home_findings() -> dict:
    """The Home page's headline numbers, read from the saved benchmark (results/benchmark_summary.csv)."""
    path = ROOT / "results" / "benchmark_summary.csv"
    picks = [("follow", "last-week-max", "follow-forecast"), ("profile", "last-week-max", "profile(lam=0.5)"),
             ("twap", "-", "twap")]
    worst = {}
    for key, fc, rule in picks:
        row = _bench_row(path, "BTCUSDT", fc, "0.3", rule)
        worst[key] = {"rule": rule, "forecaster": fc, "worst_ratio": _r(float(row["worst"])), "weeks": int(row["n"])}
    violations, rows = 0, 0
    for name in ("benchmark_summary.csv", "benchmark_summary_sun_crash.csv"):
        with (ROOT / "results" / name).open() as f:
            for r in csv.DictReader(f):
                violations += int(r["bound_violations"])
                rows += 1
    return {"source": "results/benchmark_summary.csv (BTCUSDT, 30% crash chance)", "worst_week": worst,
            "bound_violations": violations, "result_rows_checked": rows}


def _num(v: str):
    """A CSV cell as a number, True/False, or None when empty."""
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    return float(v)


def results_portfolio() -> dict:
    """The Results page's portfolio section, read from results/portfolio_b.csv (RAM, part B) and
    results/portfolio_c.csv (MOP and POP, part C): one row per rule and calendar year, as saved."""
    out = {"source": "results/portfolio_b.csv and results/portfolio_c.csv (examples/portfolio_b_benchmark.py, "
                     "examples/portfolio_c_benchmark.py)",
           "credit": "Statistics derived from Binance Vision data (data.binance.vision), CC BY-NC-SA 4.0"}
    for part in ("b", "c"):
        with (ROOT / "results" / f"portfolio_{part}.csv").open() as f:
            rows = list(csv.DictReader(f))
        out[part] = [{k: (v if k in ("year", "start", "end", "rule") else _num(v)) for k, v in r.items()} for r in rows]
    return out


def build() -> dict:
    return {"home_example.json": home_example(), "home_findings.json": home_findings(),
            "results_portfolio.json": results_portfolio()}


def dump(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":")) + "\n"


def copy_package() -> list:
    """Copy the trustdial package next to the Playground so the browser can run it (Pyodide)."""
    if PKG_DST.exists():
        shutil.rmtree(PKG_DST)
    PKG_DST.mkdir(parents=True)
    files = sorted(p.name for p in PKG_SRC.glob("*.py"))
    for name in files:
        shutil.copy2(PKG_SRC / name, PKG_DST / name)
    (PKG_DST / "FILES.txt").write_text("\n".join(files) + "\n")
    return files


if __name__ == "__main__":
    print(f"copied {len(copy_package())} package files to site/py/trustdial")
    DATA.mkdir(parents=True, exist_ok=True)
    for name, obj in build().items():
        (DATA / name).write_text(dump(obj))
        print(f"wrote site/data/{name} ({(DATA / name).stat().st_size / 1024:.0f} KB)")
