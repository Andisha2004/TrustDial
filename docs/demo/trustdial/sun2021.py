"""Pareto-optimal learning-augmented algorithms of Sun, Lee, Hajiesmaili,
Wierman and Tsang, "Pareto-Optimal Learning-Augmented Algorithms for Online
Conversion Problems", NeurIPS 2021 (arXiv:2109.01556).

Both take a prediction P of the window's maximum price and a robustness
parameter lam in [0, 1] (the distrust in P):

* lam = 0 : trust P fully  (consistency 1, robustness theta)
* lam = 1 : ignore P       (the optimal prediction-free algorithm)

Equation numbers refer to the arXiv version.
"""

from __future__ import annotations

import math
from typing import Optional

from .bounds import sun_max_search_tradeoff, sun_one_way_tradeoff
from .algorithms import ReservationPrice
from .thresholds import PiecewiseThreshold, Segment, ThresholdAlgorithm, bisect


def _check_lam(lam: float) -> float:
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    return float(lam)


def _clip_prediction(P: Optional[float], L: float, U: float) -> float:
    if P is None:
        raise ValueError("this algorithm needs a prediction P")
    if not math.isfinite(P):
        raise ValueError("prediction must be finite")
    return min(max(float(P), L), U)  # the model assumes P in [L, U]


class SunMaxSearch(ReservationPrice):
    """Sun et al. 1-max-search reservation price, Eq. (6):

        P in [L, L*eta)        : Phi = L*eta
        P in [L*eta, L*gamma)  : Phi = lam*L*gamma + (1 - lam)*P/eta
        P in [L*gamma, U]      : Phi = L*gamma

    eta(lam)-consistent and gamma(lam)-robust (Theorem 3.5), with
    eta * gamma = theta, which is Pareto-optimal (Theorem 4.1).
    """

    def __init__(self, lam: float) -> None:
        super().__init__(None)
        self.lam = _check_lam(lam)
        self.name = f"sun2021-max-search(lam={lam:g})"

    def reservation(self, L, U, prediction):
        P = _clip_prediction(prediction, L, U)
        if self.lam == 1.0:  # exactly El-Yaniv's sqrt(LU), avoiding round-off in L*gamma
            return math.sqrt(L * U)
        if self.lam == 0.0:  # exactly follow-the-forecast
            return P
        eta, gamma = sun_max_search_tradeoff(U / L, self.lam)
        if P < L * eta:
            return L * eta
        if P < L * gamma:
            return self.lam * L * gamma + (1.0 - self.lam) * P / eta
        return L * gamma


def sun_one_way_threshold(L: float, U: float, P: float, lam: float) -> PiecewiseThreshold:
    """Threshold function phi_P of Sun et al. for one-way trading, Eqs. (8)-(10)."""
    theta = U / L
    eta, gamma = sun_one_way_tradeoff(theta, lam)
    P = min(max(P, L), U)
    if theta == 1.0:
        return PiecewiseThreshold([Segment(0.0, 1.0, L)])

    # lam = 1 (eta = gamma = alpha*): Eq. (9) degenerates; phi is the classic threshold.
    if gamma - eta <= 1e-12 * gamma:
        a = gamma
        return PiecewiseThreshold([Segment(0.0, 1.0, L, (a - 1.0) * L, a, 0.0)])

    def upper(w0: float) -> Segment:  # L + (U - L) exp(gamma (w - 1)) on [w0, 1]
        return Segment(w0, 1.0, L, U - L, gamma, 1.0)

    # Eq. (9): boundary M between the two prediction regimes, and its utilisation beta.
    f9 = lambda b: (L + (eta - 1.0) * L * math.exp(eta * b)) * gamma / eta - L - (U - L) * math.exp(gamma * (b - 1.0))
    # At lam = 0 (eta = 1) the root sits exactly at beta = 1 (M = L); guard against round-off.
    beta = 1.0 if f9(1.0) >= -1e-12 * U else bisect(f9, 0.0, 1.0)
    M = L + (eta - 1.0) * L * math.exp(eta * beta)

    if P < M:  # Eq. (8a)
        return PiecewiseThreshold([
            Segment(0.0, beta, L, (eta - 1.0) * L, eta, 0.0),
            upper(beta),
        ])

    # Eq. (8b) with the unknowns of Eq. (10).
    beta2 = 1.0 + math.log((min(P * gamma / eta, U) - L) / (U - L)) / gamma

    def pieces(M1: float):
        beta1 = math.log((max(M1 / L, gamma) - 1.0) / (gamma - 1.0)) / gamma
        if P > M1:
            beta1p = beta2 - math.log((P - L) / (M1 - L)) / eta
        else:  # M1 == P: increasing eta-segment absorbed
            beta1p = beta2
        return beta1, beta1p

    def g10(M1: float) -> float:
        """Residual of the second equation of (10): eta * revenue_at_M1 - M1."""
        beta1, beta1p = pieces(M1)
        first = L * beta1 + (gamma - 1.0) * L * (math.exp(gamma * beta1) - 1.0) / gamma
        revenue = first + (beta1p - beta1) * M1 + (1.0 - beta1p) * L
        return eta * revenue - M1

    # M1 is the root of (10) in the range where the flat piece is well defined
    # (beta1 <= beta1'); the paper places it in [M, P].
    gP = g10(P)
    if gP <= 1e-9 * P:
        if gP < -1e-7 * P:
            raise RuntimeError(f"Eq. (10) has no solution for P={P}, lam={lam}, theta={theta}")
        M1 = P  # e.g. P = U: beta1' = beta2 = 1 and M1 = U
    else:
        gap = lambda m: pieces(m)[1] - pieces(m)[0]  # beta1' - beta1, increasing in M1
        lo = max(M, L * (1.0 + 1e-12))
        if gap(lo) < 0.0:
            lo = bisect(gap, lo, P)
        M1 = lo if g10(lo) >= 0.0 else bisect(g10, lo, P)
    beta1, beta1p = pieces(M1)
    if not (-1e-9 <= beta1 <= beta1p + 1e-9 and beta1p <= beta2 + 1e-9 and beta2 <= 1.0 + 1e-9):
        raise RuntimeError(f"inconsistent threshold pieces: {beta1=}, {beta1p=}, {beta2=}")
    beta1 = max(0.0, beta1)
    beta1p = min(max(beta1p, beta1), beta2)
    segs = [
        Segment(0.0, beta1, L, (gamma - 1.0) * L, gamma, 0.0),  # gamma-exponential, absorbed if M1 <= L*gamma
        Segment(beta1, beta1p, M1),  # flat at M1
        Segment(beta1p, beta2, L, M1 - L, eta, beta1p),  # eta-exponential from M1 up to P
        upper(beta2),  # gamma-exponential from P*gamma/eta up to U (absorbed if beta2 = 1)
    ]
    if beta2 >= 1.0:
        segs[-1] = Segment(1.0, 1.0, P)  # absorbed; keep phi(1) = P
        segs[-2] = Segment(beta1p, 1.0, L, M1 - L, eta, beta1p)
    return PiecewiseThreshold(segs)


class SunOneWay(ThresholdAlgorithm):
    """Sun et al. learning-augmented one-way trading, threshold of Eqs. (8)-(10).

    eta(lam)-consistent and gamma(lam)-robust (Theorem 3.6), Pareto-optimal
    (Theorem 4.2), with gamma(lam) = alpha* + (1 - lam)(theta - alpha*).
    """

    def __init__(self, lam: float) -> None:
        self.lam = _check_lam(lam)
        self.name = f"sun2021-one-way(lam={lam:g})"

    def build(self, L, U, prediction):
        return sun_one_way_threshold(L, U, _clip_prediction(prediction, L, U), self.lam)
