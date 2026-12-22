"""Week-1 algorithms: classical guarantees and naive prediction baselines.

Guaranteed (prediction-free)
    ReservationPrice        1-max-search, threshold sqrt(LU), ratio <= sqrt(theta)
    OneWayThreshold         one-way trading, exponential threshold, ratio <= alpha*
Prediction baselines (P = predicted maximum price)
    FollowForecast          sell all at the first price >= P; 1-consistent, theta-robust
    LinearBlendReservation  lam*sqrt(LU) + (1-lam)*P (Sun et al. Prop. 3.1)
Execution baseline
    TWAP                    sell 1/N each step (needs the horizon)
"""

from __future__ import annotations

import math
from typing import Optional

from .bounds import one_way_trading_ratio
from .core import OnlineAlgorithm


class ReservationPrice(OnlineAlgorithm):
    """1-max-search: sell everything at the first price >= the reservation price.

    With ``price=None`` the reservation price is El-Yaniv's sqrt(L*U), which is
    sqrt(theta)-competitive and optimal among deterministic algorithms.
    """

    name = "reservation-sqrt(LU)"

    def __init__(self, price: Optional[float] = None) -> None:
        self.fixed_price = price
        if price is not None:
            self.name = f"reservation({price:g})"

    def reservation(self, L: float, U: float, prediction: Optional[float]) -> float:
        return math.sqrt(L * U) if self.fixed_price is None else self.fixed_price

    def reset(self, L, U, horizon, prediction=None):
        self.r = self.reservation(L, U, prediction)
        self.done = False

    def step(self, price):
        if not self.done and price >= self.r:
            self.done = True
            return 1.0
        return 0.0


class FollowForecast(ReservationPrice):
    """Trust the forecast fully: reservation price = predicted maximum P.

    Exact prediction gives ratio 1, but any over-prediction (P > true max) means
    it never sells and is forced out at the final price: ratio up to theta.
    """

    name = "follow-forecast"

    def __init__(self) -> None:
        super().__init__(None)

    def reservation(self, L, U, prediction):
        if prediction is None:
            raise ValueError("FollowForecast needs a prediction")
        return prediction


class LinearBlendReservation(ReservationPrice):
    """Naive blend lam*sqrt(LU) + (1-lam)*P (Sun et al. 2021, Prop. 3.1).

    (lam*sqrt(theta) + (1-lam)*theta)-robust and only sqrt(theta)-consistent:
    a cautionary baseline showing that intuitive blending gains nothing.
    """

    def __init__(self, lam: float) -> None:
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lam must be in [0, 1]")
        super().__init__(None)
        self.lam = lam
        self.name = f"linear-blend(lam={lam:g})"

    def reservation(self, L, U, prediction):
        if prediction is None:
            raise ValueError("LinearBlendReservation needs a prediction")
        return self.lam * math.sqrt(L * U) + (1.0 - self.lam) * prediction


class OneWayThreshold(OnlineAlgorithm):
    """Optimal prediction-free one-way trading, in the threshold form of Sun et
    al. (2021, Sec. 2; derived in Sun et al. 2020). Its ratio alpha* is the
    optimal one of El-Yaniv et al. (2001, Eq. 29), whose own optimal rule is a
    different, threat-based one (their Eqs. 8 and 10).

    Threshold on the sold fraction w in [0, 1]:
        phi(w) = L + (alpha - 1) * L * exp(alpha * w),
    with alpha = alpha*(theta) = 1 + W((theta-1)/e), so phi(0) = alpha*L and
    phi(1) = U. On seeing price p the algorithm raises its sold fraction to
    phi^{-1}(p). Because it sells at p >= phi(w) over every increment, its
    revenue is at least the continuous integral, so ratio <= alpha*.
    """

    name = "one-way-threshold"

    def reset(self, L, U, horizon, prediction=None):
        self.L, self.U = L, U
        self.alpha = one_way_trading_ratio(U / L)
        self.w = 0.0

    def phi(self, w: float) -> float:
        return self.L + (self.alpha - 1.0) * self.L * math.exp(self.alpha * w)

    def phi_inv(self, p: float) -> float:
        """Target sold fraction for price p, clipped to [0, 1]."""
        a, L = self.alpha, self.L
        if a <= 1.0:  # theta == 1: every price equals L = U, sell everything
            return 1.0
        if p <= a * L:
            return 0.0
        if p >= self.U:
            return 1.0
        return min(1.0, max(0.0, math.log((p - L) / ((a - 1.0) * L)) / a))

    def step(self, price):
        target = self.phi_inv(price)
        if target > self.w:
            amt = target - self.w
            self.w = target
            return amt
        return 0.0


class TWAP(OnlineAlgorithm):
    """Time-weighted average price: sell 1/N at each of the N steps.

    No price awareness; its ratio is max/mean, which can approach theta.
    """

    name = "twap"

    def reset(self, L, U, horizon, prediction=None):
        if horizon < 1:
            raise ValueError("TWAP needs a positive horizon")
        self.slice = 1.0 / horizon

    def step(self, price):
        return self.slice
