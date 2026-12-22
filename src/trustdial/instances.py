"""Instance engine: price windows, [L, U] estimation, crash injection, and
synthetic / adversarial paths."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterator, Literal, Optional

import numpy as np


@dataclass(frozen=True)
class Instance:
    """One online-conversion instance: a price path with a known range [L, U]."""

    prices: np.ndarray
    L: float
    U: float
    name: str = ""
    start: Optional[int] = None  # index into the source series, if any

    def __post_init__(self) -> None:
        p = np.asarray(self.prices, dtype=float)
        if p.ndim != 1 or len(p) == 0:
            raise ValueError("prices must be a non-empty 1-D array")
        if not (0 < self.L <= self.U):
            raise ValueError(f"need 0 < L <= U, got L={self.L}, U={self.U}")
        object.__setattr__(self, "prices", p)

    @property
    def theta(self) -> float:
        return self.U / self.L

    @property
    def opt(self) -> float:
        return float(self.prices.max())

    def in_range(self, rtol: float = 1e-12) -> bool:
        """True if every price lies in [L, U] (the model's assumption)."""
        lo = self.L * (1 - rtol)
        hi = self.U * (1 + rtol)
        return bool(np.all((self.prices >= lo) & (self.prices <= hi)))

    def range_violations(self) -> int:
        return int(np.sum((self.prices < self.L) | (self.prices > self.U)))

    def clipped(self) -> "Instance":
        return replace(self, prices=np.clip(self.prices, self.L, self.U))


BoundsMode = Literal["oracle", "trailing"]


def rolling_windows(
    series,
    window: int,
    step: Optional[int] = None,
    *,
    bounds: BoundsMode = "oracle",
    lookback: int = 1,
    margin: float = 0.0,
    clip: bool = False,
) -> Iterator[Instance]:
    """Cut a price series into consecutive online instances.

    bounds="oracle"   : L, U = min / max of the window itself (in hindsight;
                        guarantees the model's range assumption holds).
    bounds="trailing" : L, U from the previous ``lookback`` windows, widened by
                        a multiplicative ``margin`` (L/(1+m), U*(1+m)). This is
                        realistic but can be violated; use ``clip=True`` to
                        enforce the model, or inspect ``range_violations()``.
    """
    s = np.asarray(series, dtype=float)
    step = window if step is None else step
    if window < 1 or step < 1:
        raise ValueError("window and step must be >= 1")
    if np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("series must be finite and strictly positive")
    first = 0 if bounds == "oracle" else lookback * window
    for start in range(first, len(s) - window + 1, step):
        w = s[start : start + window]
        if bounds == "oracle":
            L, U = float(w.min()), float(w.max())
        elif bounds == "trailing":
            hist = s[start - lookback * window : start]
            L, U = float(hist.min()) / (1 + margin), float(hist.max()) * (1 + margin)
        else:
            raise ValueError(f"unknown bounds mode {bounds!r}")
        inst = Instance(w.copy(), L, U, name=f"window@{start}", start=start)
        yield inst.clipped() if clip else inst


def inject_crash(
    instance: Instance,
    prob: float,
    rng: np.random.Generator,
    *,
    tail_frac: float = 0.1,
    to: Optional[float] = None,
) -> Instance:
    """With probability ``prob``, crash the last ``tail_frac`` of the window to
    price ``to`` (default: L); at least the last price always crashes.

    ``tail_frac=0`` is exactly the stress test of Sun et al. (2021, Sec. 5 and
    App. B): only the price in the last time slot drops to L. The default, 10%
    of the window, is a harsher variant of ours: it also removes the chance to
    sell during the last 10% of the week."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError("prob must be in [0, 1]")
    if rng.random() >= prob:
        return instance
    p = instance.prices.copy()
    k = max(1, int(round(tail_frac * len(p))))
    p[-k:] = instance.L if to is None else to
    return replace(instance, prices=p, name=instance.name + "+crash")


# ---------------------------------------------------------------- synthetic

def gbm_path(n: int, s0: float, sigma: float, rng: np.random.Generator, mu: float = 0.0) -> np.ndarray:
    """Geometric Brownian motion with per-step volatility ``sigma``."""
    z = rng.standard_normal(n - 1)
    logret = (mu - 0.5 * sigma**2) + sigma * z
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(logret)]))


def gbm_instance(n: int, s0: float, sigma: float, rng: np.random.Generator, **kw) -> Instance:
    p = gbm_path(n, s0, sigma, rng, **kw)
    return Instance(p, float(p.min()), float(p.max()), name="gbm")


def rise_then_crash(L: float, U: float, peak: float, n_rise: int = 200, n_after: int = 1, crash_to: Optional[float] = None) -> Instance:
    """Adversarial path: rise geometrically from L to ``peak``, then crash.

    This is the canonical worst case for threshold rules: the algorithm sells
    a little on the way up and is forced to dump the rest at the bottom.
    """
    rise = np.geomspace(L, peak, n_rise) if n_rise > 1 else np.array([peak])
    tail = np.full(n_after, L if crash_to is None else crash_to)
    return Instance(np.concatenate([rise, tail]), L, U, name=f"rise({peak:.4g})->crash")
