"""Piecewise threshold functions phi(w) and the generic threshold algorithm
(OTA, Algorithm 1 of Sun et al. 2021).

phi maps the fraction already sold, w in [0, 1], to the reservation price for
selling the next bit. It must be non-decreasing and right-continuous; it may be
flat or jump. On seeing price v with sold fraction w, OTA solves
    max_x  v*x - integral_w^{w+x} phi(u) du,
i.e. it keeps selling while phi(u) <= v, so the new sold fraction is
    w' = sup{u in [w, 1] : phi(u) <= v}   (w' = w if phi(w) > v).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .core import OnlineAlgorithm


@dataclass(frozen=True)
class Segment:
    """phi(w) = base + coef * exp(rate * (w - shift)) for w in [w0, w1).

    A flat segment has coef = 0 (value = base). The last segment of a
    threshold also covers w = w1 = 1.
    """

    w0: float
    w1: float
    base: float
    coef: float = 0.0
    rate: float = 0.0
    shift: float = 0.0

    def value(self, w: float) -> float:
        if self.coef == 0.0:
            return self.base
        return self.base + self.coef * math.exp(self.rate * (w - self.shift))

    def integral(self, a: float, b: float) -> float:
        """Integral of phi over [a, b] within this segment."""
        if b <= a:
            return 0.0
        if self.coef == 0.0 or self.rate == 0.0:
            return (self.base + self.coef) * (b - a)
        e = lambda w: math.exp(self.rate * (w - self.shift))
        return self.base * (b - a) + self.coef * (e(b) - e(a)) / self.rate

    def sup_le(self, v: float, rtol: float = 1e-12) -> Optional[float]:
        """Largest w in [w0, w1] with value(w) <= v, or None if value(w0) > v.

        Comparisons allow a relative round-off of ``rtol``: thresholds are
        built so that pieces meet exactly at prices such as P or U, and a
        last-bit rounding error must not stop OTA from selling at that price.
        """
        vt = v * (1.0 + rtol)
        if self.value(self.w0) > vt:
            return None
        if self.coef == 0.0 or self.rate == 0.0 or self.value(self.w1) <= vt:
            return self.w1
        # coef > 0, rate > 0: invert base + coef * exp(rate (w - shift)) = v
        if v - self.base <= 0.0:  # value(w0) <= v only within the round-off allowance
            return self.w0
        w = self.shift + math.log((v - self.base) / self.coef) / self.rate
        return min(max(w, self.w0), self.w1)


class PiecewiseThreshold:
    """A non-decreasing, right-continuous threshold on [0, 1] made of segments."""

    def __init__(self, segments: Sequence[Segment], tol: float = 1e-9) -> None:
        segs = [s for s in segments if s.w1 - s.w0 > 0.0]  # drop absorbed pieces
        if not segs:
            raise ValueError("threshold needs at least one non-empty segment")
        if abs(segs[0].w0) > tol or abs(segs[-1].w1 - 1.0) > tol:
            raise ValueError("segments must cover [0, 1]")
        for a, b in zip(segs, segs[1:]):
            if abs(a.w1 - b.w0) > tol:
                raise ValueError("segments must be contiguous")
            if b.value(b.w0) < a.value(a.w1) * (1 - tol) - tol:
                raise ValueError("threshold must be non-decreasing")
        self.segments: List[Segment] = segs

    def __call__(self, w: float) -> float:
        for s in self.segments:
            if w < s.w1:
                return s.value(max(w, s.w0))
        return self.segments[-1].value(self.segments[-1].w1)

    def integral(self, a: float = 0.0, b: float = 1.0) -> float:
        return sum(s.integral(max(a, s.w0), min(b, s.w1)) for s in self.segments)

    def sup_le(self, v: float, w_from: float = 0.0) -> float:
        """sup{u in [w_from, 1] : phi(u) <= v}, or w_from if phi(w_from) > v."""
        best = w_from
        for s in self.segments:
            if s.w1 <= w_from:
                continue
            seg = Segment(max(s.w0, w_from), s.w1, s.base, s.coef, s.rate, s.shift)
            u = seg.sup_le(v)
            if u is None:
                break
            best = u
            if u < s.w1:
                break
        return best


class ThresholdAlgorithm(OnlineAlgorithm):
    """OTA (Sun et al. 2021, Algorithm 1) for a threshold built per instance.

    Subclasses implement ``build(L, U, prediction) -> PiecewiseThreshold``.
    """

    name = "ota"

    def build(self, L: float, U: float, prediction: Optional[float]) -> PiecewiseThreshold:
        raise NotImplementedError

    def reset(self, L, U, horizon, prediction=None):
        self.phi = self.build(L, U, prediction)
        self.w = 0.0

    def step(self, price):
        target = self.phi.sup_le(price, self.w)
        if target > self.w:
            amt = target - self.w
            self.w = target
            return amt
        return 0.0


def bisect(f: Callable[[float], float], a: float, b: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    """Root of f on [a, b] by bisection; f(a) and f(b) must differ in sign (or be 0)."""
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0) == (fb > 0):
        raise ValueError(f"no sign change on [{a}, {b}]: f(a)={fa}, f(b)={fb}")
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = f(m)
        if fm == 0.0 or (b - a) <= tol * (1.0 + abs(m)):
            return m
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)
