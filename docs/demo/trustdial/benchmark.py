"""Benchmark: every selling rule x forecaster x crash level on real price windows.

Rules are compared at **matched robustness**: a trust level ``lam`` fixes, for
each instance (each has its own theta = U/L), the robustness
``gamma = alpha* + (1 - lam)(theta - alpha*)`` of Sun et al.'s one-way rule,
and PROFILE and ADA-PO get exactly that robustness ``r``. The 1-max-search
rules (sell everything once) are reported alongside but are a different,
harder problem.

Everything here is deterministic given the seed.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .algorithms import TWAP, FollowForecast, OneWayThreshold, ReservationPrice
from .angelopoulos2024 import AdaPO, ProfileAlgorithm, tolerance_profile
from .bounds import max_search_ratio, one_way_trading_ratio, sun_max_search_tradeoff, sun_one_way_tradeoff
from .core import OnlineAlgorithm, run
from .instances import Instance, inject_crash
from .sun2021 import SunMaxSearch, SunOneWay


def robustness_for(theta: float, lam: float) -> float:
    """Robustness r of Sun et al.'s one-way rule at trust level lam."""
    return sun_one_way_tradeoff(theta, lam)[1]


class AdaPOAtLambda(OnlineAlgorithm):
    """ADA-PO with robustness matched to Sun et al.'s one-way rule at ``lam``."""

    def __init__(self, lam: float) -> None:
        self.lam = lam
        self.name = f"ada-po(lam={lam:g})"

    def reset(self, L, U, horizon, prediction=None):
        self.inner = AdaPO(robustness_for(U / L, self.lam))
        self.inner.reset(L, U, horizon, prediction)

    def step(self, price):
        return self.inner.step(price)


class ProfileAtLambda(ProfileAlgorithm):
    """PROFILE with the paper's +-tolerance profile, robustness matched at ``lam``."""

    def __init__(self, lam: float, tolerance: float = 0.1) -> None:
        self.lam, self.tolerance = lam, tolerance
        super().__init__(lambda L, U, P: tolerance_profile(L, U, P, robustness_for(U / L, lam), tolerance),
                         name=f"profile(lam={lam:g},tol={tolerance:g})")


@dataclass(frozen=True)
class RuleSpec:
    name: str
    make: Callable[[], OnlineAlgorithm]
    uses_forecast: bool
    family: str  # "one-way" or "1-max"
    bound: Optional[Callable[[float], float]] = None  # proven worst case as a function of theta


def default_rules(lams: Sequence[float] = (0.25, 0.5, 0.75), tolerance: float = 0.1) -> List[RuleSpec]:
    rules = [
        RuleSpec("twap", TWAP, False, "one-way"),
        RuleSpec("one-way-threshold", OneWayThreshold, False, "one-way", one_way_trading_ratio),
        RuleSpec("follow-forecast", FollowForecast, True, "1-max", lambda th: th),
        RuleSpec("reservation-sqrt(LU)", ReservationPrice, False, "1-max", max_search_ratio),
    ]
    for lam in lams:
        rules += [
            RuleSpec(f"sun-one-way(lam={lam:g})", lambda lam=lam: SunOneWay(lam), True, "one-way",
                     lambda th, lam=lam: sun_one_way_tradeoff(th, lam)[1]),
            RuleSpec(f"profile(lam={lam:g})", lambda lam=lam: ProfileAtLambda(lam, tolerance), True, "one-way",
                     lambda th, lam=lam: robustness_for(th, lam)),
            RuleSpec(f"ada-po(lam={lam:g})", lambda lam=lam: AdaPOAtLambda(lam), True, "one-way",
                     lambda th, lam=lam: robustness_for(th, lam)),
            RuleSpec(f"sun-max-search(lam={lam:g})", lambda lam=lam: SunMaxSearch(lam), True, "1-max",
                     lambda th, lam=lam: sun_max_search_tradeoff(th, lam)[1]),
        ]
    return rules


@dataclass
class Row:
    asset: str
    forecaster: str
    crash_prob: float
    rule: str
    family: str
    week: int
    theta: float
    in_range: bool
    opt: float
    revenue: float
    ratio: float
    bound: float  # proven worst case for this week's theta (nan if none)
    forecast_error: float  # (P - max) / max, nan for prediction-free rules


def run_benchmark(
    asset: str,
    instances: Sequence[Instance],
    forecasts: Dict[str, Sequence[Optional[float]]],
    rules: Sequence[RuleSpec],
    crash_probs: Sequence[float] = (0.0,),
    seed: int = 0,
    crash_tail_frac: float = 0.1,
    crash_to: Optional[float] = None,
) -> List[Row]:
    """Run every rule on every instance that has a forecast from *all* forecasters.

    Crashes are drawn once per (crash level, week) with a fixed seed, so every
    rule and forecaster sees the same crashed weeks. ``crash_to`` is a fraction
    of the pre-crash last price (e.g. 0.8 = a 20% drop); None drops to L.
    Prediction-free rules are run once per crash level (forecaster "-").
    """
    keep = [k for k in range(len(instances)) if all(f[k] is not None for f in forecasts.values())]
    rows: List[Row] = []
    for q in crash_probs:
        rng = np.random.default_rng([seed, int(round(q * 1e6))])
        crashed = []
        for k in keep:
            inst = instances[k]
            to = None if crash_to is None else crash_to * float(inst.prices[-int(round(crash_tail_frac * len(inst.prices))) - 1])
            crashed.append(inject_crash(inst, q, rng, tail_frac=crash_tail_frac, to=to))
        for spec in rules:
            fnames = list(forecasts) if spec.uses_forecast else ["-"]
            for fname in fnames:
                for k, inst in zip(keep, crashed):
                    P = forecasts[fname][k] if spec.uses_forecast else None
                    if P is not None:
                        P = min(max(P, inst.L), inst.U)
                    ex = run(spec.make(), inst, prediction=P)
                    rows.append(Row(
                        asset, fname, q, spec.name, spec.family, k, inst.theta, inst.in_range(),
                        ex.opt, ex.revenue, ex.ratio,
                        spec.bound(inst.theta) if spec.bound else math.nan,
                        (P - inst.opt) / inst.opt if P is not None else math.nan,
                    ))
    return rows


def summarize(rows: Iterable[Row]) -> List[Dict]:
    """Mean / 95th percentile / worst ratio per (asset, forecaster, crash, rule),
    plus how often a proven bound was exceeded on weeks that respected [L, U].

    ``mean`` averages the weekly ratios (best price / revenue). ``mean_share``
    averages the weekly shares of the best price (revenue / best price). Report
    ``mean_share`` as "the average share": ``1 / mean`` is a different number and
    is never higher (Jensen's inequality), since it gives bad weeks more weight.
    """
    groups: Dict[Tuple, List[Row]] = {}
    for r in rows:
        groups.setdefault((r.asset, r.forecaster, r.crash_prob, r.rule, r.family), []).append(r)
    out = []
    for (asset, fc, q, rule, fam), rs in groups.items():
        x = np.array([r.ratio for r in rs])
        ok = [r for r in rs if r.in_range and not math.isnan(r.bound)]
        out.append({
            "asset": asset, "forecaster": fc, "crash_prob": q, "rule": rule, "family": fam, "n": len(rs),
            "mean": float(x.mean()), "mean_share": float((1.0 / x).mean()), "p95": float(np.percentile(x, 95)), "worst": float(x.max()),
            "bound_violations": sum(r.ratio > r.bound * (1 + 1e-9) for r in ok),
            "in_range_weeks": sum(r.in_range for r in rs),
        })
    return out


def write_csv(path, records: Sequence[Dict]) -> None:
    records = list(records)
    if not records:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def rows_as_dicts(rows: Iterable[Row]) -> List[Dict]:
    return [r.__dict__.copy() for r in rows]
