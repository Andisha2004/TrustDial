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


# --------------------------------------------------- Sun et al. (2021) trade-offs

def sun_max_search_tradeoff(theta: float, lam: float) -> tuple[float, float]:
    """(consistency eta, robustness gamma) targeted by Sun et al. for 1-max-search, Eq. (4):

        gamma(lam) = [sqrt((1-lam)^2 + 4 lam theta) - (1-lam)] / (2 lam),
        eta(lam)   = theta / gamma(lam)   (= lam*gamma + 1 - lam).

    lam = 0 trusts the prediction fully (eta=1, gamma=theta); lam = 1 ignores it
    (eta = gamma = sqrt(theta)). Pareto-optimal by Theorem 4.1.
    """
    _check_theta(theta)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    if lam == 0.0:
        return 1.0, theta
    # numerically stable form of the quadratic root: gamma = 2 theta / (sqrt(.) + (1 - lam))
    gamma = 2.0 * theta / (math.sqrt((1.0 - lam) ** 2 + 4.0 * lam * theta) + (1.0 - lam))
    return theta / gamma, gamma


def one_way_consistency_lower_bound(theta: float, gamma: float) -> float:
    """Sun et al. Theorem 4.2: a gamma-robust deterministic one-way trading
    algorithm has consistency >= theta / [theta/gamma + (theta-1)(1 - ln((theta-1)/(gamma-1))/gamma)],
    for alpha* <= gamma <= theta."""
    _check_theta(theta)
    if theta == 1.0:
        return 1.0
    a = one_way_trading_ratio(theta)
    if not (a * (1 - 1e-12) <= gamma <= theta * (1 + 1e-12)):
        raise ValueError(f"gamma must lie in [alpha*, theta] = [{a}, {theta}], got {gamma}")
    gamma = min(max(gamma, a), theta)
    return theta / (theta / gamma + (theta - 1.0) * (1.0 - math.log((theta - 1.0) / (gamma - 1.0)) / gamma))


def sun_one_way_tradeoff(theta: float, lam: float) -> tuple[float, float]:
    """(consistency eta, robustness gamma) targeted by Sun et al. for one-way trading, Eq. (7):

        gamma(lam) = alpha* + (1 - lam)(theta - alpha*),
        eta(lam)   = one_way_consistency_lower_bound(theta, gamma(lam)).
    """
    _check_theta(theta)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    a = one_way_trading_ratio(theta)
    gamma = a + (1.0 - lam) * (theta - a)
    return one_way_consistency_lower_bound(theta, gamma), gamma
