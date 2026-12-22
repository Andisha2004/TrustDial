"""Online execution engine.

An algorithm only ever sees prices one at a time through ``step``; the engine
owns the price path, enforces the inventory constraint, and forces whatever is
left to be sold at the last price (the standard online-conversion model).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .instances import Instance


class OnlineAlgorithm(ABC):
    """Sell one unit of an asset over an online price sequence.

    Subclasses implement :meth:`reset` and :meth:`step`. ``step`` receives the
    current price and returns the *amount* (fraction of the initial unit) to
    sell now. The engine clips the amount to ``[0, remaining]``.
    """

    name: str = "online-algorithm"

    @abstractmethod
    def reset(self, L: float, U: float, horizon: int, prediction: Optional[float] = None) -> None:
        """Start a new instance. ``horizon`` is provided for horizon-aware
        baselines such as TWAP; guaranteed algorithms must not rely on it."""

    @abstractmethod
    def step(self, price: float) -> float:
        """Observe ``price`` and return the amount to sell now."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}()"


@dataclass(frozen=True)
class Execution:
    """Outcome of running one algorithm on one instance."""

    algorithm: str
    sold: np.ndarray  # amount sold at each step (sums to 1)
    prices: np.ndarray
    forced: float  # amount force-sold at the final price
    revenue: float
    opt: float  # hindsight optimum = max price
    meta: dict = field(default_factory=dict)

    @property
    def ratio(self) -> float:
        """Empirical competitive ratio OPT / ALG (>= 1, lower is better)."""
        return self.opt / self.revenue


def run(
    algorithm: OnlineAlgorithm,
    instance: Instance,
    prediction: Optional[float] = None,
    *,
    eps: float = 1e-12,
) -> Execution:
    """Run ``algorithm`` online over ``instance`` and return the execution."""
    prices = np.asarray(instance.prices, dtype=float)
    n = len(prices)
    algorithm.reset(instance.L, instance.U, n, prediction)
    sold = np.zeros(n)
    remaining = 1.0
    for t, p in enumerate(prices):
        amt = float(algorithm.step(float(p)))
        if not np.isfinite(amt):
            raise ValueError(f"{algorithm!r} returned non-finite amount {amt}")
        amt = min(max(amt, 0.0), remaining)
        if remaining - amt < eps:  # avoid float dust
            amt = remaining
        sold[t] = amt
        remaining -= amt
        if remaining <= 0.0:
            break
    forced = remaining
    sold[-1] += forced
    revenue = float(np.dot(sold, prices))
    return Execution(
        algorithm=algorithm.name,
        sold=sold,
        prices=prices,
        forced=forced,
        revenue=revenue,
        opt=float(prices.max()),
        meta={"prediction": prediction, "L": instance.L, "U": instance.U},
    )
