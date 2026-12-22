"""Python side of the interactive demo (docs/demo/index.html).

The page runs this file and an unchanged copy of the ``trustdial`` package in the
browser with Pyodide, so the demo uses exactly the library's code. Every function
returns plain dicts and lists that the page turns into JSON.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from trustdial import (
    AdaPO, FollowForecast, Instance, OneWayThreshold, ProfileAlgorithm, SunOneWay, rise_then_crash, run,
    sun_one_way_tradeoff, tolerance_profile,
)

RULES = ("Sun et al.", "PROFILE", "ADA-PO", "One-way threshold", "Follow the forecast")
USES_FORECAST = {"Sun et al.": True, "PROFILE": True, "ADA-PO": True, "One-way threshold": False, "Follow the forecast": True}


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
    """Robustness r shared by the three forecast rules, Sun et al.'s consistency, and PROFILE's profile."""
    _check(L, U, P, lam, tol)
    eta, r = sun_one_way_tradeoff(U / L, lam)
    prof = tolerance_profile(L, U, P, r, tol)
    return {"theta": U / L, "robustness": r, "sun_consistency": eta,
            "profile_breakpoints": list(prof.breakpoints), "profile_ratios": list(prof.ratios)}


def _algorithms(L, U, P, lam, tol):
    g = guarantees(L, U, P, lam, tol)
    prof = tolerance_profile(L, U, P, g["robustness"], tol)
    return g, {
        "Sun et al.": SunOneWay(lam),
        "PROFILE": ProfileAlgorithm(prof),
        "ADA-PO": AdaPO(g["robustness"]),
        "One-way threshold": OneWayThreshold(),
        "Follow the forecast": FollowForecast(),
    }


def price_path(L: float, U: float, peak: float, kind: str = "rise-crash", seed: int = 0, n: int = 300) -> np.ndarray:
    """A path whose highest price is exactly ``peak``.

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


def simulate(L: float, U: float, P: float, lam: float, peak: float, tol: float = 0.1,
             kind: str = "rise-crash", seed: int = 0, n: int = 300) -> Dict:
    """Run every rule on one path: what it sold when, its revenue and its ratio."""
    g, algs = _algorithms(L, U, P, lam, tol)
    prices = price_path(L, U, peak, kind, seed, n)
    inst = Instance(prices, L, U)
    out = {"guarantees": g, "prices": prices.tolist(), "best": float(prices.max()), "rules": {}}
    for name, alg in algs.items():
        ex = run(alg, inst, prediction=P if USES_FORECAST[name] else None)
        out["rules"][name] = {"cum_sold": np.cumsum(ex.sold).tolist(), "revenue": ex.revenue, "ratio": ex.ratio}
    return out


def selling_curves(L: float, U: float, P: float, lam: float, tol: float = 0.1, n: int = 300) -> Dict:
    """Each rule's selling curve: the share sold by the time a rising price first reaches each level."""
    _, algs = _algorithms(L, U, P, lam, tol)
    levels = np.geomspace(L, U, n)
    inst = Instance(np.r_[levels, L], L, U)  # the final drop only forces out what is left
    curves = {}
    for name, alg in algs.items():
        ex = run(alg, inst, prediction=P if USES_FORECAST[name] else None)
        curves[name] = np.minimum(np.cumsum(ex.sold[:-1]), 1.0).tolist()
    return {"levels": levels.tolist(), "curves": curves}


def ratio_vs_peak(L: float, U: float, P: float, lam: float, tol: float = 0.1, points: int = 60, n: int = 300) -> Dict:
    """Worst-case ratio of the three forecast rules for each place the peak could land (rise, then crash)."""
    g = guarantees(L, U, P, lam, tol)
    peaks = np.unique(np.r_[np.geomspace(L * 1.0001, U, points), [P * 0.999, P, min(U, P * 1.001)]])
    peaks = peaks[(peaks >= L) & (peaks <= U)]
    res = {k: [] for k in RULES[:3]}
    _, algs = _algorithms(L, U, P, lam, tol)
    for pk in peaks:
        inst = rise_then_crash(L, U, float(pk), n_rise=n)
        for k in res:
            res[k].append(run(algs[k], inst, prediction=P).ratio)
    return {"peaks": peaks.tolist(), "ratios": res, "guarantees": g}
