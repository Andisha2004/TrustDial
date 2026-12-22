"""PROFILE and ADA-PO from Elenter, Angelopoulos, Dürr and Lefki,
"Overcoming Brittleness in Pareto-Optimal Learning Augmented Algorithms",
NeurIPS 2024 (arXiv:2408.04122).

The paper normalises rates to [1, M]; here prices in [L, U] are divided by L
internally, so M = theta = U / L. Ratios are scale-free, so nothing else changes.

* A **performance profile** is a step function over the true maximum price:
  "if the peak lands in [q_i, q_{i+1}), my ratio must be <= t_i". It lets the
  user ask for graceful degradation around a forecast instead of the
  all-or-nothing consistency/robustness pair. ``profile_threshold`` runs
  Algorithm 1 (PROFILE): it decides feasibility in O(l) and, if feasible,
  returns the threshold of an OTA that respects the profile (Thm 4.1, Cor 4.1).
* ``AdaPO`` is Algorithm 2: an adaptive Pareto-optimal rule that sells the
  minimum needed (threat-based) below the forecast and the maximum that keeps
  r-robustness at or above it. It dominates every other Pareto-optimal
  algorithm on every sequence (Thm 5.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from .bounds import one_way_trading_ratio
from .core import OnlineAlgorithm
from .thresholds import PiecewiseThreshold, Segment, ThresholdAlgorithm, bisect

_FEAS_TOL = 1e-12


@dataclass(frozen=True)
class Profile:
    """A performance profile over the true maximum price (Definition 3.2).

    ``breakpoints`` = [q_1 = L, q_2, ..., q_{l+1} = U] in price units and
    ``ratios`` = [t_1, ..., t_l]: if the peak lies in [q_i, q_{i+1}) (the last
    interval is closed), the ratio must be at most t_i. The paper also asks the
    ratios to be unimodal (decreasing, then increasing) with the forecast in
    the lowest interval; ``validate(prediction)`` checks that, but PROFILE
    itself works for any step function.
    """

    breakpoints: Tuple[float, ...]
    ratios: Tuple[float, ...]

    def __post_init__(self) -> None:
        q, t = tuple(map(float, self.breakpoints)), tuple(map(float, self.ratios))
        object.__setattr__(self, "breakpoints", q)
        object.__setattr__(self, "ratios", t)
        if len(q) != len(t) + 1 or len(t) == 0:
            raise ValueError("need len(breakpoints) == len(ratios) + 1 >= 2")
        if q[0] <= 0 or any(b <= a for a, b in zip(q, q[1:])):
            raise ValueError("breakpoints must be positive and strictly increasing")
        if any(not (x >= 1.0 and math.isfinite(x)) for x in t):
            raise ValueError("ratios must be finite and >= 1")

    @property
    def L(self) -> float:
        return self.breakpoints[0]

    @property
    def U(self) -> float:
        return self.breakpoints[-1]

    def ratio_for(self, peak: float) -> float:
        """The ratio the profile allows when the true maximum is ``peak``."""
        q = self.breakpoints
        for i, t in enumerate(self.ratios):
            if peak < q[i + 1]:
                return t
        return self.ratios[-1]

    def scaled(self, a: float) -> "Profile":
        """The extension G_a = a * F (Definition 3.4)."""
        return Profile(self.breakpoints, tuple(max(1.0, a * x) for x in self.ratios))

    def validate(self, prediction: Optional[float] = None) -> None:
        """Check Definition 3.2: ratios decrease to a minimum, then increase,
        and the prediction (if given) is in a minimum interval."""
        t = self.ratios
        k = min(range(len(t)), key=t.__getitem__)
        if any(t[i] < t[i + 1] for i in range(k)) or any(t[i] > t[i + 1] for i in range(k, len(t) - 1)):
            raise ValueError("profile ratios must be non-increasing then non-decreasing")
        if prediction is not None and abs(self.ratio_for(prediction) - t[k]) > 1e-12 * t[k]:
            raise ValueError("the prediction must lie in an interval with the smallest ratio")


@dataclass(frozen=True)
class ProfileResult:
    feasible: bool
    w_end: float  # utilisation w_{l+1} reached at the top breakpoint (feasible iff <= 1)
    threshold: Optional[PiecewiseThreshold]


def profile_threshold(profile: Profile) -> ProfileResult:
    """Algorithm 1 (PROFILE): decide feasibility and build the threshold.

    Works on normalised rates q / L in [1, M]. For each interval it either
    extends the curve with an exponential piece starting at the reservation
    rate rho_i = t_i (s + 1 - w_i) (increasing part of the profile, lines 3-7),
    or first sells at q_i up to w'_i so the ratio at q_i is exactly t_i, then
    extends (decreasing part, lines 9-14). If rho_i already exceeds q_{i+1}
    nothing has to be sold in that interval and the piece is absorbed.
    """
    L = profile.L
    q = [x / L for x in profile.breakpoints]
    t = profile.ratios
    M = q[-1]
    w, s = 0.0, 0.0
    segs: List[Segment] = []  # in price units
    for i, ti in enumerate(t):
        qi, qn = q[i], q[i + 1]
        rho = ti * (s + 1.0 - w)
        if rho < qi:  # decreasing part: sell at q_i first (lines 9-13)
            wp = (qi - ti * (s - w * qi + 1.0)) / (ti * (qi - 1.0))
            if wp > 1.0 + _FEAS_TOL:
                return ProfileResult(False, wp, None)
            wp = max(wp, w)
            segs.append(Segment(w, wp, qi * L))
            s += qi * (wp - w)
            w = wp
            rho = ti * (s + 1.0 - w)  # = q_i by construction
        if rho >= qn:  # no sale needed while the peak is in this interval
            continue
        if rho <= 1.0:  # t_i = 1 with nothing left to sell: cannot reach q_{i+1} > 1
            return ProfileResult(False, math.inf, None)
        w_next = w + math.log((qn - 1.0) / (rho - 1.0)) / ti
        seg = Segment(w, min(w_next, 1.0), L, (rho - 1.0) * L, ti, w)
        if w_next > 1.0 + _FEAS_TOL:
            return ProfileResult(False, w_next, None)
        w_next = min(w_next, 1.0)
        s += seg.integral(w, w_next) / L
        segs.append(seg)
        w = w_next
    segs.append(Segment(w, 1.0, M * L))  # everything left sells at (or above) U
    return ProfileResult(True, w, PiecewiseThreshold(segs if segs[-1].w1 - segs[0].w0 > 0 else segs))


def is_feasible(profile: Profile) -> bool:
    """FEASIBLE(F): does some online algorithm respect the profile? (Theorem 4.1)"""
    return profile_threshold(profile).feasible


def smallest_feasible(make: Callable[[float], Profile], lo: float, hi: float, tol: float = 1e-10) -> float:
    """Binary search (Remark 4.1) for the smallest x in [lo, hi] such that
    ``make(x)`` is feasible, assuming feasibility is monotone in x."""
    if not is_feasible(make(hi)):
        raise ValueError(f"profile is infeasible even at x = {hi}")
    if is_feasible(make(lo)):
        return lo
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if is_feasible(make(mid)):
            hi = mid
        else:
            lo = mid
    return hi


def tolerance_profile(L: float, U: float, prediction: float, robustness: float, tolerance: float = 0.1,
                      inner: Optional[float] = None) -> Profile:
    """The profile used in the paper's experiments (Section 6).

    Three intervals: [L, (1-tol)P) -> r, [(1-tol)P, (1+tol)P) -> t2, [(1+tol)P, U] -> r.
    If ``inner`` is None, t2 is the smallest feasible value (binary search in
    [1, r]). Intervals that fall outside [L, U] are dropped.
    """
    if not 0 < L < U:
        raise ValueError("need 0 < L < U")
    P = min(max(prediction, L), U)
    lo_q, hi_q = max(L, (1 - tolerance) * P), min(U, (1 + tolerance) * P)

    def make(t2: float) -> Profile:
        qs, ts = [L], []
        if lo_q > L:
            qs.append(lo_q); ts.append(robustness)
        if hi_q < U:
            qs.append(hi_q); ts.append(t2)
            qs.append(U); ts.append(robustness)
        else:
            qs.append(U); ts.append(t2)
        return Profile(tuple(qs), tuple(ts))

    if inner is not None:
        return make(inner)
    return make(smallest_feasible(make, 1.0, robustness))


class ProfileAlgorithm(ThresholdAlgorithm):
    """OTA with the PROFILE threshold (Corollary 4.1).

    Pass a fixed ``Profile`` (in the instance's price units), or a
    ``factory(L, U, prediction) -> Profile`` such as ``tolerance_profile``.
    """

    def __init__(self, profile, name: str = "profile") -> None:
        self.profile = profile
        self.name = name

    def build(self, L, U, prediction):
        prof = self.profile(L, U, prediction) if callable(self.profile) else self.profile
        if abs(prof.L - L) > 1e-9 * L or abs(prof.U - U) > 1e-9 * U:
            raise ValueError("profile breakpoints must span the instance range [L, U]")
        res = profile_threshold(prof)
        if not res.feasible:
            raise ValueError(f"profile is infeasible (needs utilisation {res.w_end:.4g} > 1)")
        return res.threshold


class AdaPO(OnlineAlgorithm):
    """Algorithm 2 (ADA-PO): adaptive Pareto-optimal one-way trading.

    ``robustness`` r must lie in [alpha*, theta]. Below the forecast it sells
    the minimum keeping the ratio <= r if the price crashed now (threat-based);
    at or above the forecast it sells the most it can while staying r-robust,
    i.e. the largest w with
        (r * (s + 1 - p*w_i + w*(p - 1)) - 1) * exp(r * (1 - w)) + 1 >= M
    (Appendix C). The forecast is only used from the first price >= P onward,
    so it can arrive late (Remark 5.1).
    """

    def __init__(self, robustness: float) -> None:
        self.r = float(robustness)
        self.name = f"ada-po(r={robustness:g})"

    def reset(self, L, U, horizon, prediction=None):
        if prediction is None:
            raise ValueError("ADA-PO needs a prediction")
        self.L, self.M = L, U / L
        a = one_way_trading_ratio(self.M)
        if not (a * (1 - 1e-9) <= self.r <= self.M * (1 + 1e-9)):
            raise ValueError(f"robustness must be in [alpha*, theta] = [{a:.6g}, {self.M:.6g}]")
        self.p_hat = min(max(prediction / L, 1.0), self.M)
        self.w = 0.0
        self.s = 0.0  # profit so far, normalised by L
        self.best = 0.0  # so the first price always counts as a new maximum

    def _target(self, p: float) -> float:
        r, w, s, M = self.r, self.w, self.s, self.M
        if p < self.p_hat:  # phase 1: threat-based minimum
            if p <= 1.0:
                return w
            return (p - r * (s + 1.0 - w * p)) / (r * (p - 1.0))
        # phase 2: maximum keeping r-robustness
        X = lambda x: s + 1.0 - p * w + x * (p - 1.0)  # profit + leftover if we sold up to x at p
        if r * X(1.0) >= M * (1 - 1e-12):  # line 10: selling everything is already r-robust
            return 1.0
        # F(x) >= 0 is constraint [M]: after selling up to x at p, the r-robust
        # curve that follows still reaches M by full utilisation. F rises while
        # r*X(x) < p (selling now is required for robustness), then falls.
        F = lambda x: (r * X(x) - 1.0) * math.exp(r * (1.0 - x)) + 1.0 - M
        x_peak = w if p <= 1.0 else min(1.0, max(w, w + (p / r - X(w)) / (p - 1.0)))  # where r*X(x) = p
        if F(x_peak) < -1e-12 * M:
            # Only reachable through round-off (e.g. r = alpha* exactly): sell what
            # robustness at this price requires and nothing more.
            return x_peak
        if F(1.0) >= 0.0:
            return 1.0
        return bisect(F, x_peak, 1.0) if F(x_peak) > 0.0 else x_peak

    def step(self, price):
        p = price / self.L
        if p <= self.best:
            return 0.0  # only a new maximum can require (or allow) a sale
        self.best = p
        target = min(max(self._target(p), self.w), 1.0)
        amt = target - self.w
        self.w = target
        self.s += p * amt
        return amt
