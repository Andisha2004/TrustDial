"""Online portfolio selection with ranking predictions (RAM).

Implements the Rebalanced Arithmetic Mean portfolio with predictions (RAM) of
Zhang, Zhao & Zomaya, "Online Portfolio Selection with ML Predictions",
NeurIPS 2025, following the paper's Algorithm 1, plus the comparison rules the
paper uses.

Set-up
------
There are ``m`` assets and ``n`` periods. ``x[i, j] > 0`` is the *price
relative* of asset ``j`` in period ``i`` (its price at the end of the period
divided by its price at the start). A portfolio is a vector of weights on the
simplex (non-negative, summing to 1; no shorting). Starting wealth is 1, and a
portfolio ``b`` grows wealth by ``b @ x[i]`` in period ``i``.

Before each period a forecaster gives a *ranking* of the assets, best
predicted return first. RAM uses only the order, not predicted sizes.

RAM, each period:

1. sort the current weights from largest to smallest;
2. give the k-th largest weight to the asset ranked k-th;
3. let the period's prices move, and hold (the weights drift with prices; no
   other trading).

So RAM never trades except to *swap* which asset holds which weight. With
equal starting weights this is ``m`` equal pots of money, and each period the
pots are re-assigned to assets by the ranking.

Guarantees (Theorem 2.1 of the paper), both checked by ``tests/test_portfolio.py``:

* robustness, for *any* rankings: wealth >= the geometric mean over assets of
  each asset's own final wealth, ``(prod_j prod_i x[i, j]) ** (1/m)``;
* consistency, for the *perfect* ranking: wealth >= ``(1/m) * prod_i max_j x[i, j]``,
  i.e. at least 1/m of what moving everything into each period's best asset
  would earn.

The paper's Eq. 5 writes the weight update in a different form from its
Algorithm 1; this module follows Algorithm 1, which is also what the authors'
code (github.com/mroymd/OPML) runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _check_relatives(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("price relatives must be a 2-D array (periods, assets)")
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        raise ValueError("price relatives must be finite and > 0")
    return x


@dataclass
class PortfolioRun:
    """Result of running a portfolio rule.

    ``wealth[i]`` is wealth after period ``i`` (start is 1). ``weights[i]`` is
    the portfolio held *during* period ``i`` (after any trade at its start).
    """

    wealth: np.ndarray
    weights: np.ndarray

    @property
    def final(self) -> float:
        return float(self.wealth[-1])


def ram(x, rankings, start: Optional[np.ndarray] = None) -> PortfolioRun:
    """Run RAM on price relatives ``x`` (n, m) with ``rankings`` (n, m).

    ``rankings[i]`` lists asset indices for period ``i``, predicted best first.
    ``start`` is the starting portfolio (default: equal weights).
    """
    x = _check_relatives(x)
    n, m = x.shape
    rankings = np.asarray(rankings, dtype=int)
    if rankings.shape != (n, m):
        raise ValueError(f"rankings must have shape {(n, m)}, got {rankings.shape}")
    for i in range(n):
        if not np.array_equal(np.sort(rankings[i]), np.arange(m)):
            raise ValueError(f"rankings[{i}] is not a permutation of 0..{m - 1}")
    b = np.full(m, 1.0 / m) if start is None else np.asarray(start, dtype=float)
    if b.shape != (m,) or np.any(b < 0) or not np.isclose(b.sum(), 1.0):
        raise ValueError("start must be a weight vector on the simplex")

    wealth = np.empty(n)
    held = np.empty((n, m))
    s = 1.0
    for i in range(n):
        desc = np.sort(b)[::-1]
        b_new = np.empty(m)
        b_new[rankings[i]] = desc          # k-th largest weight -> k-th ranked asset
        growth = float(b_new @ x[i])
        s *= growth
        wealth[i] = s
        held[i] = b_new
        b = b_new * x[i] / growth          # hold: weights drift with prices
    return PortfolioRun(wealth, held)


# ---------------------------------------------------------------- comparison rules

def constant_rebalanced(x, b=None) -> PortfolioRun:
    """Rebalance back to fixed weights ``b`` every period (default equal: UCRP)."""
    x = _check_relatives(x)
    n, m = x.shape
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, dtype=float)
    growth = x @ b
    return PortfolioRun(np.cumprod(growth), np.tile(b, (n, 1)))


def buy_and_hold(x, b=None) -> PortfolioRun:
    """Buy weights ``b`` once and never trade (default equal: the arithmetic mean)."""
    x = _check_relatives(x)
    n, m = x.shape
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, dtype=float)
    value = np.cumprod(x, axis=0) * b      # value of each pot after each period
    wealth = value.sum(axis=1)
    before = np.vstack([b, value[:-1]])
    return PortfolioRun(wealth, before / before.sum(axis=1, keepdims=True))


def geometric_mean_benchmark(x) -> float:
    """``(prod_j prod_i x[i, j]) ** (1/m)``: RAM's robustness floor."""
    x = _check_relatives(x)
    return float(np.exp(np.log(x).sum() / x.shape[1]))


def best_asset_in_hindsight(x) -> float:
    """Final wealth of the single asset that did best over the whole run."""
    x = _check_relatives(x)
    return float(np.exp(np.log(x).sum(axis=0).max()))


def best_switching_in_hindsight(x) -> float:
    """``prod_i max_j x[i, j]``: all money in each period's best asset (OPT)."""
    x = _check_relatives(x)
    return float(np.exp(np.log(x.max(axis=1)).sum()))


def consistency_floor(x) -> float:
    """RAM's wealth floor with a perfect ranking: OPT / m."""
    x = _check_relatives(x)
    return best_switching_in_hindsight(x) / x.shape[1]


# ---------------------------------------------------------------- rankings

def perfect_rankings(x) -> np.ndarray:
    """Clairvoyant ranking: each period's assets sorted by realised return, best first."""
    x = _check_relatives(x)
    return np.argsort(-x, axis=1, kind="stable")


def adversarial_rankings(x) -> np.ndarray:
    """Reversed ranking: worst realised return first."""
    x = _check_relatives(x)
    return np.argsort(x, axis=1, kind="stable")


def noisy_rankings(x, p: float, rng: np.random.Generator) -> np.ndarray:
    """The paper's synthetic forecaster D_p (Eq. 10), p in [0, 1].

    p = 0 is the reversed ranking, 1/2 a uniformly random one, 1 the perfect one.
    For p <= 1/2: reversed with probability 1 - 2p, else random.
    For p > 1/2: perfect with probability 2p - 1, else random. Drawn per period.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    x = _check_relatives(x)
    n, m = x.shape
    good, bad = perfect_rankings(x), adversarial_rankings(x)
    out = np.empty((n, m), dtype=int)
    for i in range(n):
        u = rng.random()
        if p <= 0.5 and u < 1 - 2 * p:
            out[i] = bad[i]
        elif p > 0.5 and u >= 2 * (1 - p):
            out[i] = good[i]
        else:
            out[i] = rng.permutation(m)
    return out
