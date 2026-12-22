"""Python side of the website's Playground (site/playground.html).

The page runs this file and an unchanged copy of the ``trustdial`` package in the
browser with Pyodide, so every number on the page comes from the library's own code.
Every function returns plain dicts and lists that the page turns into JSON.
Tested in tests/test_site_playground.py.
"""

from __future__ import annotations

import functools
import json
import math
from typing import Dict, Iterable, Optional

import numpy as np

from trustdial import (
    AdaPO, FollowForecast, Instance, LastWindowMax, OneWayThreshold, ProfileAlgorithm, ReservationPrice, SunOneWay, TWAP,
    gbm_path, inject_crash, rise_then_crash, rolling_windows, run, sun_one_way_tradeoff, tolerance_profile,
)

RULES = ("Sun et al.", "PROFILE", "ADA-PO", "One-way threshold", "Reservation price", "Sell evenly", "Follow the forecast")
USES_FORECAST = {"Sun et al.": True, "PROFILE": True, "ADA-PO": True, "One-way threshold": False,
                 "Reservation price": False, "Sell evenly": False, "Follow the forecast": True}
FORECAST_RULES = ("Sun et al.", "PROFILE", "ADA-PO")
THRESHOLD_RULES = tuple(r for r in RULES if r != "Sell evenly")  # rules whose sales depend only on the highest price so far
WEEK = 288 * 7  # one week of 5-minute prices


def _check(L: float, U: float, P: float, lam: float, tol: float) -> None:
    if not (0 < L < U):
        raise ValueError("need 0 < L < U")
    if not (L <= P <= U):
        raise ValueError("forecast must lie in [L, U]")
    if not (0 <= lam <= 1):
        raise ValueError("lambda must be in [0, 1]")
    if not (0 < tol < 1):
        raise ValueError("tolerance must be in (0, 1)")


def guarantees(L: float, U: float, P: float, lam: float, tol: float = 0.1) -> Dict:
    """Each rule's proven worst-case ratio ("promise") on [L, U], plus PROFILE's profile.

    The three forecast rules share the robustness r of Sun et al. at this lambda.
    One-way threshold: alpha* (El-Yaniv et al. 2001). Reservation price: sqrt(theta).
    Sell evenly and follow-the-forecast promise nothing better than theta, which any rule that sells inside [L, U] meets.
    """
    _check(L, U, P, lam, tol)
    theta = U / L
    eta, r = sun_one_way_tradeoff(theta, lam)
    alpha = sun_one_way_tradeoff(theta, 1.0)[1]
    prof = tolerance_profile(L, U, P, r, tol)
    promise = {"Sun et al.": r, "PROFILE": r, "ADA-PO": r, "One-way threshold": alpha,
               "Reservation price": math.sqrt(theta), "Sell evenly": theta, "Follow the forecast": theta}
    return {"theta": theta, "robustness": r, "sun_consistency": eta, "alpha": alpha, "promise": promise,
            "profile_best": float(min(prof.ratios)),
            "profile_breakpoints": list(prof.breakpoints), "profile_ratios": list(prof.ratios)}


def _algorithms(L, U, P, lam, tol):
    g = guarantees(L, U, P, lam, tol)
    prof = tolerance_profile(L, U, P, g["robustness"], tol)
    return g, {
        "Sun et al.": SunOneWay(lam),
        "PROFILE": ProfileAlgorithm(prof),
        "ADA-PO": AdaPO(g["robustness"]),
        "One-way threshold": OneWayThreshold(),
        "Reservation price": ReservationPrice(),
        "Sell evenly": TWAP(),
        "Follow the forecast": FollowForecast(),
    }


def _pick(rules: Optional[Iterable[str]]):
    names = RULES if rules is None else tuple(r for r in RULES if r in set(rules))
    if not names:
        raise ValueError("choose at least one rule")
    return names


def price_path(L: float, U: float, peak: float, kind: str = "rise-crash", seed: int = 0, n: int = 300) -> np.ndarray:
    """A made-up path whose highest price is exactly ``peak``.

    "rise-crash": rise geometrically from L to the peak, then crash to L (the worst case).
    "random"    : a random walk mapped into [L, peak], ending wherever the walk ends.
    """
    if not (L <= peak <= U):
        raise ValueError("peak must lie in [L, U]")
    if kind == "rise-crash":
        return rise_then_crash(L, U, peak, n_rise=n, n_after=max(1, n // 10)).prices
    if kind == "random":
        w = np.cumsum(np.random.default_rng(seed).normal(size=n))
        if w.max() == w.min():
            return np.full(n, peak)
        return L + (peak - L) * (w - w.min()) / (w.max() - w.min())
    raise ValueError("kind must be 'rise-crash' or 'random'")


def crypto_week(sigma: float, seed: int = 0, lookback: int = 4, margin: float = 0.10, start: float = 100.0) -> Dict:
    """A simulated week that moves like a real one, set up exactly as the benchmark sets up real weeks.

    ``lookback`` + 1 weeks of 5-minute prices follow geometric Brownian motion with per-step
    volatility ``sigma`` (measured from Binance data by examples/calibrate_site_weeks.py).
    The last week is the one to sell in. Its range [L, U] is the trailing ``lookback`` weeks'
    lowest and highest price, widened by ``margin``; the forecast is last week's high.
    """
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    rng = np.random.default_rng(seed)
    series = gbm_path((lookback + 1) * WEEK, start, sigma, rng)
    inst = list(rolling_windows(series, WEEK, bounds="trailing", lookback=lookback, margin=margin))[-1]
    forecast = float(LastWindowMax().predict(series, inst.start, WEEK))
    forecast = min(max(forecast, inst.L), inst.U)
    return {"prices": inst.prices, "L": float(inst.L), "U": float(inst.U), "forecast": forecast,
            "start": int(inst.start)}


@functools.lru_cache(maxsize=4)
def _real_file(path: str) -> Dict:
    with open(path) as f:
        return json.load(f)


def real_week(path: str, index: int) -> Dict:
    """One real week from the credited extract (site/data/real_weeks/*.json; Binance Vision, CC BY-NC-SA 4.0).

    Its L, U and forecast were set as in the benchmark: the past four weeks' range widened by 10%,
    and last week's high.
    """
    w = _real_file(path)["weeks"][int(index)]
    return {"prices": np.asarray(w["close"], float), "L": float(w["L"]), "U": float(w["U"]),
            "forecast": float(w["forecast"]), "start": w["start"]}


def week_info(sigma: float, seed: int = 0) -> Dict:
    """The range and forecast of ``crypto_week(sigma, seed)``, without its prices."""
    wk = crypto_week(sigma, seed)
    p = wk["prices"]
    return {"L": wk["L"], "U": wk["U"], "forecast": wk["forecast"], "low": float(p.min()), "high": float(p.max()),
            "in_range": bool(wk["L"] <= p.min() and p.max() <= wk["U"])}


def _thin(a: np.ndarray, k: int = 600) -> list:
    """Keep about k points for drawing, always including the highest price."""
    a = np.asarray(a, float)
    if len(a) <= k:
        return list(range(len(a)))
    idx = set(np.linspace(0, len(a) - 1, k).round().astype(int).tolist())
    idx.add(int(np.argmax(a)))
    return sorted(idx)


def simulate(L: float, U: float, P: float, lam: float, peak: Optional[float] = None, tol: float = 0.1,
             kind: str = "rise-crash", seed: int = 0, n: int = 300, crash: bool = False, crash_tail: float = 0.0,
             sigma: float = 0.0015, rules: Optional[Iterable[str]] = None,
             path: Optional[str] = None, index: int = 0) -> Dict:
    """Run the chosen rules on one path: what each sold when, its revenue and its ratio.

    kind "rise-crash" and "random" use the given L, U and peak. kind "crypto" simulates a week
    with ``crypto_week(sigma, seed)``, and kind "real" takes week ``index`` of the extract at ``path``;
    both use that week's own L and U (P is kept inside them).
    ``crash`` drops the end of the week to L: only the last price when ``crash_tail`` is 0
    (Sun et al.'s test), or the last ``crash_tail`` share of the week.
    """
    names = _pick(rules)
    if kind in ("crypto", "real"):
        wk = crypto_week(sigma, seed) if kind == "crypto" else real_week(path, index)
        L, U = wk["L"], wk["U"]
        P = min(max(P, L), U)
        inst = Instance(wk["prices"], L, U)
    else:
        if peak is None:
            raise ValueError("peak is needed for made-up paths")
        _check(L, U, P, lam, tol)
        inst = Instance(price_path(L, U, peak, kind, seed, n), L, U)
    if crash and kind != "rise-crash":  # a crash drops the end of the week to L
        inst = inject_crash(inst, 1.0, np.random.default_rng(0), tail_frac=crash_tail)
    g, algs = _algorithms(L, U, P, lam, tol)
    keep = _thin(inst.prices)
    out = {"guarantees": g, "L": L, "U": U, "P": P, "steps": len(inst.prices), "t": keep,
           "prices": inst.prices[keep].tolist(), "best": float(inst.prices.max()), "last": float(inst.prices[-1]),
           "in_range": bool(inst.in_range()), "rules": {}}
    for name in names:
        ex = run(algs[name], inst, prediction=P if USES_FORECAST[name] else None)
        out["rules"][name] = {"cum_sold": np.cumsum(ex.sold)[keep].tolist(), "revenue": ex.revenue, "ratio": ex.ratio}
    return out


def selling_curves(L: float, U: float, P: float, lam: float, tol: float = 0.1, n: int = 300,
                   rules: Optional[Iterable[str]] = None) -> Dict:
    """Each threshold rule's selling curve: the share sold by the time a rising price first reaches each level.

    "Sell evenly" is left out: it sells by the clock, not by the price.
    """
    _, algs = _algorithms(L, U, P, lam, tol)
    levels = np.geomspace(L, U, n)
    inst = Instance(np.r_[levels, L], L, U)  # the final drop only forces out what is left
    curves = {}
    for name in _pick(rules):
        if name not in THRESHOLD_RULES:
            continue
        ex = run(algs[name], inst, prediction=P if USES_FORECAST[name] else None)
        curves[name] = np.minimum(np.cumsum(ex.sold[:-1]), 1.0).tolist()
    return {"levels": levels.tolist(), "curves": curves}


def ratio_vs_peak(L: float, U: float, P: float, lam: float, tol: float = 0.1, points: int = 60, n: int = 300,
                  rules: Optional[Iterable[str]] = None) -> Dict:
    """Worst-case ratio of each chosen threshold rule for every place the peak could land (rise, then crash)."""
    g = guarantees(L, U, P, lam, tol)
    peaks = np.unique(np.r_[np.geomspace(L * 1.0001, U, points), [P * 0.999, P, min(U, P * 1.001)]])
    peaks = peaks[(peaks >= L) & (peaks <= U)]
    _, algs = _algorithms(L, U, P, lam, tol)
    names = [r for r in _pick(rules) if r in THRESHOLD_RULES]
    res = {k: [] for k in names}
    for pk in peaks:
        inst = rise_then_crash(L, U, float(pk), n_rise=n)
        for k in names:
            res[k].append(run(algs[k], inst, prediction=P if USES_FORECAST[k] else None).ratio)
    return {"peaks": peaks.tolist(), "ratios": res, "guarantees": g}
