"""Week 5b: how should the trust dial lambda be set?

    pip install -e ".[ml]"
    python examples/week5b_lambda.py --symbols BTCUSDT ETHUSDT --start 2021-01 --end 2025-11

For each asset, forecaster, crash level and rule family (Sun et al. one-way,
PROFILE, ADA-PO) it runs the rule at lambda = 0, 0.1, ..., 1 on every week, then
compares ways of choosing lambda week by week (fixed, best in hindsight,
follow-the-leader, hedge). Weeks are taken in time order. Writes
results/lambda_study.csv (summary statistics only; no raw market data).
"""

import argparse
from pathlib import Path

import numpy as np

from trustdial import download_klines, load_klines, rolling_windows
from trustdial.benchmark import ProfileAtLambda, AdaPOAtLambda, RuleSpec, run_benchmark, write_csv
from trustdial.lambda_selection import best_in_hindsight, fixed, follow_the_leader, hedge, hedge_regret_bound, regret
from trustdial.predictors import GBMPeakForecaster, LastWindowMax, walk_forward_forecasts
from trustdial.sun2021 import SunOneWay

ap = argparse.ArgumentParser()
ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
ap.add_argument("--start", default="2021-01")
ap.add_argument("--end", default="2025-11")
ap.add_argument("--dest", default="data/binance")
ap.add_argument("--out", default="results")
ap.add_argument("--crash", nargs="+", type=float, default=[0.0, 0.1, 0.3])
ap.add_argument("--margin", type=float, default=0.10)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

GRID = np.round(np.linspace(0, 1, 11), 2)
FAMILIES = {"sun-one-way": SunOneWay, "profile": ProfileAtLambda, "ada-po": AdaPOAtLambda}
rules = [RuleSpec(f"{fam}|{lam:g}", (lambda c=cls, l=lam: c(l)), True, "one-way")
         for fam, cls in FAMILIES.items() for lam in GRID]

W = 288 * 7
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
summary = []
for sym in args.symbols:
    prices = load_klines(download_klines(sym, "5m", args.start, args.end, args.dest)).close
    weeks = list(rolling_windows(prices, W, bounds="trailing", lookback=4, margin=args.margin))
    fc = {
        "last-week-max": [LastWindowMax().predict(prices, w.start, W) for w in weeks],
        "gbm-q0.3": walk_forward_forecasts(prices, weeks, lambda: GBMPeakForecaster(quantile=0.3), W,
                                           train_stride=288, min_train=52, retrain_every=4),
    }
    rows = run_benchmark(sym, weeks, fc, rules, crash_probs=args.crash, seed=args.seed)
    for f in fc:
        for q in args.crash:
            for fam in FAMILIES:
                sub = [r for r in rows if r.forecaster == f and r.crash_prob == q and r.rule.startswith(fam + "|")]
                wk = sorted({r.week for r in sub})
                idx = {w: i for i, w in enumerate(wk)}
                eff = np.zeros((len(wk), len(GRID)))
                for r in sub:
                    eff[idx[r.week], list(GRID).index(float(r.rule.split("|")[1]))] = r.revenue / r.opt
                T, K = eff.shape
                mid = list(GRID).index(0.5)
                sels = [fixed(eff, 0, "fixed lam=0"), fixed(eff, mid, "fixed lam=0.5"), fixed(eff, K - 1, "fixed lam=1"),
                        best_in_hindsight(eff), follow_the_leader(eff, start=mid), hedge(eff)]
                for s in sels:
                    d = s.summary()
                    d.update(asset=sym, forecaster=f, crash_prob=q, family=fam,
                             mean_lambda=float((s.weights * GRID).sum(1).mean()),
                             regret=regret(s, eff), regret_bound=hedge_regret_bound(T, K))
                    d.pop("mean_lambda_index")
                    summary.append(d)
    print(f"{sym}: {len(weeks)} weeks done")

cols = ["asset", "forecaster", "crash_prob", "family", "method", "weeks", "mean", "mean_share", "p95", "worst",
        "mean_lambda", "regret", "regret_bound"]
write_csv(out / "lambda_study.csv", [{c: d[c] for c in cols} for d in summary])
print(f"wrote {out}/lambda_study.csv ({len(summary)} lines)")
