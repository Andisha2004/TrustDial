"""Python side of the website's portfolio playground (runs in the browser with Pyodide).

A year of daily prices for eight coins is simulated from statistics measured on real Binance coins
(site/data/portfolio_market.json, from examples/calibrate_site_portfolio.py). The rules then invest in it:
RAM (Zhang, Zhao and Zomaya, NeurIPS 2025) with a ranking of the coins, MOP and, with fees, POP (the same
authors, NeurIPS 2026) with a forecast of each coin's next-day gain, and the plain baselines. The forecast's
quality is the paper's synthetic forecaster D_p (trustdial.portfolio.noisy_rankings): p = 1 is always right,
1/2 a random order, 0 always backwards. MOP and POP get a forecast that puts the coins in the same order:
the day's true gains, re-ordered to follow the ranking, so with p = 1 it is the exact forecast.
"""
from __future__ import annotations

import json

import numpy as np

from trustdial.portfolio import buy_and_hold, constant_rebalanced, noisy_rankings, ram, ranking_accuracy
from trustdial.portfolio_frontier import consistency_lower_bound, gm_path, mop_gm, pop_gm, with_costs

_MARKET = None


def load_market(path: str) -> dict:
    global _MARKET
    with open(path) as f:
        _MARKET = json.load(f)
    return {"coins": _MARKET["coins"]}


def market(seed: int, days: int = 365) -> np.ndarray:
    """Daily price relatives (days x 8): correlated normal log returns with the measured means, sds and correlations."""
    m = _MARKET
    sd, mu, corr = np.array(m["sd"]), np.array(m["mean"]), np.array(m["corr"])
    cov = corr * np.outer(sd, sd)
    rng = np.random.default_rng(seed)
    return np.exp(rng.multivariate_normal(mu, cov, size=days))


def forecast_from_ranking(x: np.ndarray, rankings: np.ndarray) -> np.ndarray:
    """Next-day gains in the ranking's order: the coin ranked first gets the day's largest true gain, and so on."""
    y = np.empty_like(x)
    srt = -np.sort(-x, axis=1)
    for i in range(len(x)):
        y[i, rankings[i]] = srt[i]
    return y


def _thin(a: np.ndarray, n: int = 184) -> list:
    idx = np.unique(np.linspace(0, len(a) - 1, n).round().astype(int))
    return [round(float(a[i]), 6) for i in idx]


def simulate(seed: int, p: float, fee: float, days: int = 365, include_pop: bool = False) -> dict:
    """Run every rule on one simulated year. ``fee`` is charged on each sale and each purchase (0.001 = 0.1%),
    after the fact for the rules that ignore fees. POP, which plans for fees, takes seconds to minutes per year,
    so the website leaves it out (``include_pop=False``); its results on real coins are on the Results page."""
    x = market(seed, days)
    rng = np.random.default_rng(10_000 + seed)
    rk = noisy_rankings(x, p, rng)
    y = forecast_from_ranking(x, rk)
    runs = {"Buy and hold": buy_and_hold(x), "Rebalance equally": constant_rebalanced(x), "RAM": ram(x, rk), "MOP": mop_gm(x, y)}
    paths = {k: (with_costs(r, x, fee, fee) if fee > 0 else r.wealth) for k, r in runs.items()}
    if fee > 0 and include_pop:
        paths["POP"] = pop_gm(x, y, fee, fee).wealth
    gm = gm_path(x)
    opt = float(np.prod(x.max(axis=1)))
    acc = ranking_accuracy(x, rk)
    days_idx = np.unique(np.linspace(0, days - 1, 184).round().astype(int))
    return {
        "days": [int(i) + 1 for i in days_idx],
        "gm": _thin(gm), "paths": {k: _thin(v) for k, v in paths.items()},
        "final": {k: round(float(v[-1]), 6) for k, v in paths.items()},
        # the promise: RAM and MOP never end a day below GM without fees (and POP after fees). With fees charged
        # after the fact, RAM and MOP have no such promise, and the check shows whether they still kept it.
        "floor_ok": {k: bool(np.all(v >= gm * (1 - 1e-9))) for k, v in paths.items() if k in ("RAM", "MOP", "POP")},
        "gm_final": round(float(gm[-1]), 6),
        "best_coin": round(float(np.prod(x, axis=0).max()), 6),
        "opt": opt, "opt_over_m": opt / x.shape[1],
        "mop_perfect_bound": float(consistency_lower_bound(x)),
        "top_hit": round(float(acc["top_hit"]), 4), "spearman": round(float(acc["spearman"]), 4),
        "coin_growth": [round(float(v), 4) for v in np.prod(x, axis=0)],
    }
