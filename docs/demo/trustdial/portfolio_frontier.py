"""Optimal robustness-consistency trade-off for portfolios with predictions.

Implements Zhang, Zhao & Zomaya, "Learning-Augmented Online Portfolio
Selection: Optimal Robustness-Consistency Tradeoffs", NeurIPS 2026:

* ``mop_gm``  : Algorithm 1, MOP_GM, frictionless;
* ``pop_gm``  : Algorithm 2, POP^Phi_GM, with proportional transaction costs;
* the one-step safe set B(sigma) and its closed-form optimiser (Lemma A.5);
* the consistency lower bound of Theorem 3.4 / A.7;
* ``with_costs`` : the paper's cost model applied *ex post* to any run.

Notation as in the paper: ``x[i, j] > 0`` is the gross return of asset ``j`` in
period ``i``; ``y[i]`` is a prediction of ``x[i]`` (positive numbers, any
source). GM wealth is ``prod_i prod_j x[i, j] ** (1/m)``.

The key fact (Lemma 3.3 / A.4): a policy never ends below GM, for *any*
prediction, exactly when each period's portfolio satisfies

    prod_j b_j >= (sigma_i / m) ** m,   sigma_i = GM_{i-1} / wealth_{i-1},

i.e. ``D_KL(u || b) <= log(1 / sigma_i)``. The more the policy is ahead of GM
(smaller sigma), the further it may lean away from equal weights. MOP_GM leans
as far as allowed in the direction the prediction prefers:
``b = argmax_{b in B(sigma)} b . y``.

With costs (Section 4, Lemma A.13), rebalancing from the drifted weights ``a``
to ``b`` keeps the fraction ``Phi = 1 - (k_s + k_b) / 2 * ||a - b||_1`` of
wealth, and the safe set becomes ``prod_j b_j >= (sigma / (m Phi)) ** m``.
POP_GM maximises ``Phi * b . y`` over it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .portfolio import PortfolioRun, _check_relatives, geometric_mean_benchmark

__all__ = [
    "FrontierRun", "in_safe_set", "safe_argmax", "mop_gm", "consistency_lower_bound",
    "cost_factor", "in_safe_set_with_costs", "pop_gm", "with_costs", "drifted",
]


@dataclass
class FrontierRun(PortfolioRun):
    """A portfolio run plus the residuals ``sigma[i]`` and, with costs, the
    cost factors ``phi[i]`` (1 when there are no costs)."""

    sigma: np.ndarray = None
    phi: np.ndarray = None


# ---------------------------------------------------------------- frictionless

def in_safe_set(b, sigma: float, tol: float = 1e-12) -> bool:
    """``b`` is in B(sigma): on the simplex and ``prod b >= (sigma/m)^m`` (in logs)."""
    b = np.asarray(b, dtype=float)
    m = b.size
    if np.any(b <= 0) or abs(b.sum() - 1) > 1e-9:
        return False
    return float(np.log(b).sum()) >= m * math.log(sigma / m) - tol


def safe_argmax(y, sigma: float, iters: int = 200) -> np.ndarray:
    """The maximiser of ``b . y`` over B(sigma) (Lemma A.5).

    KKT gives ``b_j proportional to 1 / (mu - y_j)`` with ``mu > max y`` and the
    product constraint active. We solve for ``t = mu - max y > 0`` by bisection
    on ``log t``: as t grows, b moves from the top asset to equal weights and
    ``sum log b`` rises monotonically to ``m log(1/m)``.
    Degenerate cases: sigma >= 1 or all ``y`` equal give equal weights.
    """
    y = np.asarray(y, dtype=float)
    m = y.size
    u = np.full(m, 1.0 / m)
    if m == 1:
        return np.ones(1)
    if sigma >= 1.0 or np.ptp(y) == 0.0:
        return u
    target = m * math.log(sigma / m)
    gap = y.max() - y                       # >= 0, zero at the top asset(s)
    scale = float(np.ptp(y))

    def weights(log_t):
        inv = 1.0 / (gap + scale * math.exp(log_t))
        return inv / inv.sum()

    lo, hi = -60.0, 60.0                    # t from scale*e^-60 to scale*e^60
    if np.log(weights(lo)).sum() >= target:   # constraint never binds in range
        return weights(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.log(weights(mid)).sum() >= target:
            hi = mid
        else:
            lo = mid
    return weights(hi)                      # hi side is always feasible


def mop_gm(x, y) -> FrontierRun:
    """Algorithm 1 (MOP_GM): each period, the safe portfolio the prediction likes best.

    Wealth never ends below GM for any ``y`` (Theorem 3.4.1). With
    ``y[i] = alpha_i x[i] + beta_i`` (a perfect prediction up to scale and shift)
    it earns the most any GM-robust policy can (Theorem 3.4.2, Remark 3.5).
    """
    x = _check_relatives(x)
    y = np.asarray(y, dtype=float)
    if y.shape != x.shape or np.any(~np.isfinite(y)):
        raise ValueError("predictions must be finite and the same shape as x")
    n, m = x.shape
    log_gm = np.log(x).mean(axis=1)         # per-period log GM factor
    wealth, held, sig = np.empty(n), np.empty((n, m)), np.empty(n)
    log_s = log_g = 0.0
    for i in range(n):
        sigma = min(1.0, math.exp(log_g - log_s))
        b = safe_argmax(y[i], sigma)
        log_s += math.log(float(b @ x[i]))
        log_g += log_gm[i]
        wealth[i], held[i], sig[i] = math.exp(log_s), b, sigma
    return FrontierRun(wealth, held, sigma=sig, phi=np.ones(n))


def consistency_lower_bound(x) -> float:
    """Theorem 3.4.2: with perfect predictions MOP_GM earns at least
    ``(1/m) [OPT + (m-1) (GM^m / OPT)^(1/(m-1))]`` (>= OPT/m and >= GM)."""
    x = _check_relatives(x)
    m = x.shape[1]
    log_opt = float(np.log(x.max(axis=1)).sum())
    if m == 1:
        return math.exp(log_opt)
    log_gm = float(np.log(x).sum()) / m
    return (math.exp(log_opt) + (m - 1) * math.exp((m * log_gm - log_opt) / (m - 1))) / m


# ---------------------------------------------------------------- transaction costs

def cost_factor(a, b, k_sell: float, k_buy: float) -> float:
    """``Phi(a -> b) = 1 - (k_sell + k_buy)/2 * ||a - b||_1``: the share of wealth
    left after rebalancing from ``a`` to ``b`` (Section 4; k_sell + k_buy <= 1/2)."""
    return 1.0 - 0.5 * (k_sell + k_buy) * float(np.abs(np.asarray(a) - np.asarray(b)).sum())


def drifted(b, x) -> np.ndarray:
    """Weights after one period of price moves: ``b * x / (b . x)`` (Eq. 7)."""
    w = np.asarray(b, dtype=float) * np.asarray(x, dtype=float)
    return w / w.sum()


def in_safe_set_with_costs(b, sigma: float, a, k_sell: float, k_buy: float, tol: float = 1e-12) -> bool:
    """Lemma A.11 / A.13: ``Phi >= sigma`` and ``prod b >= (sigma / (m Phi))^m``."""
    b = np.asarray(b, dtype=float)
    m = b.size
    if np.any(b <= 0) or abs(b.sum() - 1) > 1e-9:
        return False
    phi = cost_factor(a, b, k_sell, k_buy)
    if phi <= 0 or phi < sigma - tol:
        return False
    return m * math.log(phi) + float(np.log(b).sum()) >= m * math.log(sigma / m) - tol


def _safety_margin(b, sigma, a, kappa):
    """``m log Phi + sum log b - m log(sigma/m)``; >= 0 means safe."""
    m = b.size
    if np.any(b <= 0):
        return -np.inf
    phi = 1.0 - 0.5 * kappa * float(np.abs(a - b).sum())
    if phi <= 0:
        return -np.inf
    return m * math.log(phi) + float(np.log(b).sum()) - m * math.log(sigma / m)


def _pop_step(y, sigma, a, kappa, tol=1e-9):
    """One step of Algorithm 2: maximise ``Phi(a->b) b . y`` over the safe set.

    ``log Phi + log(b . y)`` is concave and the safe set is convex (``log Phi``
    and ``sum log b`` are concave), so this is a convex problem. We write the
    trade as ``b = a + p - q`` with ``p, q > 0`` (so ``Phi = 1 - kappa/2 *
    sum(p + q)``) and solve it with a log-barrier interior-point method: damped
    Newton steps on ``t*(log Phi + log b.y) + sum log p + sum log q + log g``
    under ``sum p = sum q``, where ``g >= 0`` is the safety condition, raising
    ``t`` tenfold until the optimality gap ``(2m+1)/t`` is below ``tol``.
    If ``a`` sits on the edge of the safe set (the usual case after a step
    that used the whole budget), a first phase moves inside it by maximising
    ``g``. Every iterate keeps ``g > 0``, so the answer is always safe; if no
    point is strictly safe the step does not trade, which is always safe.
    Checked against an independent conic solver (cvxpy with Clarabel) on every
    day of the coin benchmark and on random states (see the test file).
    """
    m = a.size
    if kappa == 0.0:
        return safe_argmax(y, sigma)
    if sigma >= 1.0:                        # Phi >= sigma = 1 forces no trade
        return a.copy()
    ys = y / y.max()                        # scale does not change the argmax
    c = 0.5 * kappa
    target = m * math.log(sigma / m)
    eq = np.concatenate([np.ones(m), -np.ones(m)])     # sum p - sum q = 0
    one = np.ones(2 * m)
    w = np.concatenate([ys, -ys])

    def safety(z):
        b = a + z[:m] - z[m:]
        phi = 1.0 - c * z.sum()
        if phi <= 0 or np.any(b <= 0):
            return None
        g = m * math.log(phi) + float(np.log(b).sum()) - target
        ib = 1.0 / b
        dg = -m * c / phi * one + np.concatenate([ib, -ib])
        d2 = np.diag(ib * ib)
        hg = -m * c * c / phi ** 2 * np.outer(one, one) + np.block([[-d2, d2], [d2, -d2]])
        return g, dg, hg, b, phi

    def value(z, t, phase):                 # barrier value only, for the line search
        if np.any(z <= 0):
            return None
        b = a + z[:m] - z[m:]
        phi = 1.0 - c * z.sum()
        if phi <= 0 or np.any(b <= 0):
            return None
        g = m * math.log(phi) + float(np.log(b).sum()) - target
        val = float(np.log(z).sum())
        if phase == 1:
            return val + t * g
        v = float(b @ ys)
        if g <= 0 or v <= 0:
            return None
        return val + t * (math.log(phi) + math.log(v)) + math.log(g)

    def barrier(z, t, phase):
        if np.any(z <= 0):
            return None
        sf = safety(z)
        if sf is None:
            return None
        g, dg, hg, b, phi = sf
        val, grad, hess = float(np.log(z).sum()), 1.0 / z, -np.diag(1.0 / z ** 2)
        if phase == 1:                      # phase 1: maximise g itself
            return val + t * g, grad + t * dg, hess + t * hg, g
        v = float(b @ ys)
        if g <= 0 or v <= 0:
            return None
        val += t * (math.log(phi) + math.log(v)) + math.log(g)
        grad = grad + t * (-c / phi * one + w / v) + dg / g
        hess = (hess + t * (-(c * c) / phi ** 2 * np.outer(one, one) - np.outer(w, w) / v ** 2)
                + hg / g - np.outer(dg, dg) / g ** 2)
        return val, grad, hess, g

    def centre(z, t, phase, stop_when_safe=False):
        k = np.zeros((2 * m + 1, 2 * m + 1))
        for _ in range(200):
            val, grad, hess, g = barrier(z, t, phase)
            if stop_when_safe and g > 0:
                return z, True
            sc = 1.0 / np.sqrt(np.abs(np.diag(hess)))   # Jacobi scaling
            k[:2 * m, :2 * m] = hess * np.outer(sc, sc)
            k[:2 * m, -1] = k[-1, :2 * m] = eq * sc
            rhs = np.concatenate([-grad * sc, [0.0]])
            try:
                dz = sc * np.linalg.solve(k, rhs)[:2 * m]
            except np.linalg.LinAlgError:
                dz = sc * np.linalg.lstsq(k, rhs, rcond=None)[0][:2 * m]
            dec = float(grad @ dz)          # Newton decrement squared
            if dec / 2 < 1e-9:
                break
            s = 1.0
            while s > 1e-20:                # backtracking, staying strictly inside
                nxt = value(z + s * dz, t, phase)
                if nxt is not None and nxt >= val + 0.25 * s * dec:
                    break
                s *= 0.5
            if s <= 1e-20:
                break
            z = z + s * dz
        return z, barrier(z, t, phase)[3] > 0

    margin_a = float(np.log(a).sum()) - target          # safety margin of a (Phi = 1)
    if margin_a > 1e-9:
        delta = min(1e-3, 0.5 * (1 - math.exp(-margin_a / m)) / (2 * c * m))
        z = np.tile(np.minimum(delta, 0.25 * a), 2)      # p = q keeps b = a
    else:
        z = np.tile(np.minimum(1e-4, 0.25 * a), 2)
        t, ok = 1.0, False
        while t < 1e14 and not ok:
            z, ok = centre(z, t, 1, stop_when_safe=True)
            t *= 10
        if not ok:
            return a.copy()
    t = 1.0
    while True:
        z, _ = centre(z, t, 2)
        if (2 * m + 1) / t < tol:
            break
        t *= 10
    b = a + z[:m] - z[m:]
    b = b / b.sum()                         # removes round-off only
    if _safety_margin(b, sigma, a, kappa) >= 0:
        return b
    lo, hi = 0.0, 1.0                       # round-off guard: pull back towards a
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _safety_margin(a + mid * (b - a), sigma, a, kappa) >= 0:
            lo = mid
        else:
            hi = mid
    return a + lo * (b - a)


def pop_gm(x, y, k_sell: float, k_buy: float) -> FrontierRun:
    """Algorithm 2 (POP^Phi_GM): MOP_GM made aware of trading costs.

    After costs, wealth never ends below GM for any ``y`` (Lemma A.13). With
    exact predictions no rule can be best on every path (Theorem 4.2), but this
    greedy rule cannot be beaten on every path either (Proposition 4.3).
    The first purchase is free (the paper's convention).
    """
    x = _check_relatives(x)
    y = np.asarray(y, dtype=float)
    if y.shape != x.shape:
        raise ValueError("predictions must be the same shape as x")
    if k_sell < 0 or k_buy < 0 or k_sell + k_buy > 0.5:
        raise ValueError("need 0 <= k_sell, k_buy and k_sell + k_buy <= 1/2")
    kappa = k_sell + k_buy
    n, m = x.shape
    log_gm = np.log(x).mean(axis=1)
    a = np.full(m, 1.0 / m)
    wealth, held, sig, phis = np.empty(n), np.empty((n, m)), np.empty(n), np.empty(n)
    log_s = log_g = 0.0
    for i in range(n):
        sigma = min(1.0, math.exp(log_g - log_s))
        b = _pop_step(y[i], sigma, a, kappa) if i > 0 else np.full(m, 1.0 / m)
        phi = cost_factor(a, b, k_sell, k_buy) if i > 0 else 1.0
        log_s += math.log(phi) + math.log(float(b @ x[i]))
        log_g += log_gm[i]
        wealth[i], held[i], sig[i], phis[i] = math.exp(log_s), b, sigma, phi
        a = drifted(b, x[i])
    return FrontierRun(wealth, held, sigma=sig, phi=phis)


def with_costs(run: PortfolioRun, x, k_sell: float, k_buy: float) -> np.ndarray:
    """Wealth path of a cost-unaware run once the paper's costs are charged
    *ex post* (Section 5): each period from the second keeps ``Phi(a(i) -> b(i))``,
    with ``a(i)`` the drift of the previous holding. Decisions are unchanged."""
    x = _check_relatives(x)
    b = run.weights
    log_s = np.log((b * x).sum(axis=1))
    for i in range(1, len(x)):
        log_s[i] += math.log(cost_factor(drifted(b[i - 1], x[i - 1]), b[i], k_sell, k_buy))
    return np.exp(np.cumsum(log_s))


def gm_path(x) -> np.ndarray:
    """GM wealth after each period."""
    x = _check_relatives(x)
    return np.exp(np.cumsum(np.log(x).mean(axis=1)))
