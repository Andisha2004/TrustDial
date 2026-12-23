"""Choosing the trust level lambda from experience.

Every rule in the benchmark has a dial ``lam`` (0 = trust the forecast, 1 =
ignore it). Which setting is best depends on how good the forecasts turn out to
be, which is only known afterwards. This module compares ways of setting the
dial week by week, using only past weeks:

* ``fixed``               : one lambda for every week (no learning).
* ``best_in_hindsight``   : the single lambda that was best over all weeks.
                            Not an online method: it is the yardstick.
* ``follow_the_leader``   : each week, use the lambda with the best average so far.
* ``hedge``               : multiplicative weights over the lambda grid. The coin
                            is *split* across the lambda settings in proportion to
                            the weights, and each part is sold by its own rule.

Inputs are a matrix ``eff[t, k]`` = revenue / best price of week ``t`` under
grid point ``k`` (the efficiency, in (0, 1]; the competitive ratio is
``1 / eff``). The loss of a week is ``1 - eff``, in [0, 1).

Two facts make ``hedge`` safe for one-way trading:

1. Splitting is a valid online algorithm: revenue is linear in the amount sold,
   so the split earns exactly ``sum_k w_k * eff[t, k]`` (times the best price).
2. Its ratio is at most the weighted average of the parts' ratios (Jensen,
   1/x is convex), so it never exceeds the worst proven bound among the
   lambda settings it mixes. Keep the grid to lambda >= lam_min to keep a
   robustness guarantee.

Hedge with ``eta = sqrt(8 ln K / T)`` has regret at most ``sqrt(T ln K / 2)``
against the best fixed lambda in hindsight (Freund & Schapire 1997; Cesa-Bianchi
& Lugosi 2006, Thm 2.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from .core import OnlineAlgorithm


@dataclass
class Selection:
    """Outcome of a selection method over T weeks."""

    name: str
    eff: np.ndarray  # (T,) efficiency earned each week
    weights: np.ndarray  # (T, K) weight put on each grid point each week (one-hot for single picks)

    @property
    def ratio(self) -> np.ndarray:
        return 1.0 / self.eff

    def summary(self) -> Dict[str, float]:
        r = self.ratio
        return {"method": self.name, "weeks": len(r), "mean": float(r.mean()),
                "mean_share": float(self.eff.mean()),
                "p95": float(np.quantile(r, 0.95)), "worst": float(r.max()),
                "mean_lambda_index": float((self.weights * np.arange(self.weights.shape[1])).sum(1).mean())}


def _check(eff) -> np.ndarray:
    e = np.asarray(eff, dtype=float)
    if e.ndim != 2 or e.shape[0] < 1 or e.shape[1] < 1:
        raise ValueError("eff must be a (weeks, grid) matrix")
    if np.any(~np.isfinite(e)) or np.any(e <= 0) or np.any(e > 1 + 1e-9):
        raise ValueError("efficiencies must lie in (0, 1]")
    return e


def fixed(eff, k: int, name: Optional[str] = None) -> Selection:
    e = _check(eff)
    w = np.zeros_like(e)
    w[:, k] = 1.0
    return Selection(name or f"fixed[{k}]", e[:, k].copy(), w)


def best_in_hindsight(eff) -> Selection:
    """The single grid point with the highest mean efficiency (uses the future)."""
    e = _check(eff)
    k = int(np.argmax(e.mean(0)))
    return fixed(e, k, name="best-in-hindsight")


def follow_the_leader(eff, start: int, warmup: int = 4) -> Selection:
    """Week t uses the grid point with the best mean efficiency over weeks < t.

    For the first ``warmup`` weeks (too little history) it uses ``start``.
    Ties go to the lowest index among the best.
    """
    e = _check(eff)
    T, K = e.shape
    w = np.zeros_like(e)
    cum = np.zeros(K)
    for t in range(T):
        k = start if t < warmup else int(np.argmax(cum / t))
        w[t, k] = 1.0
        cum += e[t]
    return Selection("follow-the-leader", (w * e).sum(1), w)


def hedge_rate(T: int, K: int) -> float:
    """Learning rate that gives the sqrt(T ln K / 2) regret bound for losses in [0, 1]."""
    return math.sqrt(8.0 * math.log(K) / T) if K > 1 else 0.0


def hedge_regret_bound(T: int, K: int) -> float:
    return math.sqrt(T * math.log(K) / 2.0)


def hedge(eff, eta: Optional[float] = None, prior: Optional[Sequence[float]] = None) -> Selection:
    """Multiplicative weights over the grid; each week the coin is split by the weights.

    Weights for week t depend only on weeks < t. ``eta`` defaults to
    ``hedge_rate(T, K)``; ``prior`` gives the starting weights (default uniform).
    """
    e = _check(eff)
    T, K = e.shape
    eta = hedge_rate(T, K) if eta is None else float(eta)
    logw = np.zeros(K) if prior is None else np.log(np.asarray(prior, dtype=float) / np.sum(prior))
    w = np.zeros_like(e)
    for t in range(T):
        p = np.exp(logw - logw.max())
        w[t] = p / p.sum()
        logw -= eta * (1.0 - e[t])
    return Selection(f"hedge(eta={eta:.3g})", (w * e).sum(1), w)


def regret(sel: Selection, eff) -> float:
    """Total loss of ``sel`` minus total loss of the best fixed grid point.

    A week's loss is the share of the best price that was missed (``1 - eff``), so
    ``regret / weeks`` is exactly how far the method's average share is below that of
    the best fixed lambda. It can be negative: a method that changes lambda from week
    to week can beat every fixed one.
    """
    e = _check(eff)
    return float((1 - sel.eff).sum() - (1 - e).sum(0).min())


class Split(OnlineAlgorithm):
    """Sell a ``weights[k]`` share of the coin with ``algorithms[k]`` (fact 1 above).

    Each part keeps its own inventory and is clipped like the engine clips a
    whole algorithm, so the revenue is the weighted sum of the parts' revenues.
    """

    def __init__(self, algorithms: Sequence[OnlineAlgorithm], weights: Sequence[float]) -> None:
        w = np.asarray(weights, dtype=float)
        if len(algorithms) != len(w) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("need one non-negative weight per algorithm")
        self.algorithms, self.weights = list(algorithms), w / w.sum()
        self.name = "split(" + ",".join(a.name for a in self.algorithms) + ")"

    def reset(self, L, U, horizon, prediction=None):
        for a in self.algorithms:
            a.reset(L, U, horizon, prediction)
        self.left = np.ones(len(self.algorithms))

    def step(self, price):
        total = 0.0
        for i, a in enumerate(self.algorithms):
            amt = min(max(float(a.step(price)), 0.0), self.left[i])
            self.left[i] -= amt
            total += self.weights[i] * amt
        return total
