"""Closed-form competitive-ratio bounds from the literature.

All ratios are OPT / ALG (>= 1, lower is better), where OPT is the hindsight
maximum price and ALG is the algorithm's revenue from selling one unit.

References
----------
El-Yaniv, Fiat, Karp, Turpin (2001), "Optimal search and one-way trading
online algorithms", Algorithmica 30.
Sun, Lee, Hajiesmaili, Wierman, Tsang (2021), "Pareto-Optimal
Learning-Augmented Algorithms for Online Conversion Problems", NeurIPS 2021,
arXiv:2109.01556.
"""

from __future__ import annotations

import math


def _check_theta(theta: float) -> None:
    if not (theta >= 1.0 and math.isfinite(theta)):
        raise ValueError(f"theta = U/L must be finite and >= 1, got {theta!r}")


def lambert_w0(x: float, tol: float = 1e-14, max_iter: int = 100) -> float:
    """Principal branch W0 of the Lambert W function for x >= 0 (Halley's method)."""
    if x < 0:
        raise ValueError("lambert_w0 is only implemented for x >= 0")
    if x == 0:
        return 0.0
    w = math.log1p(x) if x < math.e else math.log(x) - math.log(math.log(x))
    for _ in range(max_iter):
        ew = math.exp(w)
        f = w * ew - x
        wp1 = w + 1.0
        step = f / (ew * wp1 - (w + 2.0) * f / (2.0 * wp1))
        w -= step
        if abs(step) <= tol * (1.0 + abs(w)):
            break
    return w


def max_search_ratio(theta: float) -> float:
    """Optimal deterministic ratio for 1-max-search: sqrt(theta) (El-Yaniv et al. 2001)."""
    _check_theta(theta)
    return math.sqrt(theta)


def one_way_trading_ratio(theta: float) -> float:
    """Optimal ratio alpha* for one-way trading with known [L, U].

    alpha* = 1 + W((theta - 1) / e), equivalently the root of
    (alpha - 1) * exp(alpha) = theta - 1  (Sun et al. 2021, Sec. 2;
    El-Yaniv et al. 2001). Grows like ln(theta).
    """
    _check_theta(theta)
    if theta == 1.0:
        return 1.0
    return 1.0 + lambert_w0((theta - 1.0) / math.e)


def linear_blend_robustness(theta: float, lam: float) -> float:
    """Robustness of the naive blended reservation price lam*sqrt(LU) + (1-lam)*P.

    Sun et al. 2021, Prop. 3.1: (lam*sqrt(theta) + (1-lam)*theta)-robust and
    sqrt(theta)-consistent, i.e. blending buys no consistency at all.
    """
    _check_theta(theta)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    return lam * math.sqrt(theta) + (1.0 - lam) * theta


def pareto_max_search_consistency_lower_bound(theta: float, gamma: float) -> float:
    """Sun et al. 2021: any gamma-robust deterministic 1-max-search algorithm
    has consistency >= theta / gamma (for sqrt(theta) <= gamma <= theta)."""
    _check_theta(theta)
    return theta / gamma
