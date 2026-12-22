"""Forecasters of a window's maximum price.

Every forecaster only looks at prices strictly before the window starts, so
it can be used online. Conventions: ``series`` is a 1-D price array, a window
starting at index ``t`` covers ``series[t : t + window]``, and the forecast is
made at time ``t`` from ``series[:t]``.

* ``previous_window_max`` / ``LastWindowMax``: the previous window's maximum,
  the prediction used by Sun et al. (2021).
* ``GBMPeakForecaster``: gradient-boosted trees (scikit-learn) on volatility,
  range and momentum features, predicting log(max / last price). Install with
  ``pip install -e ".[ml]"``.
* ``walk_forward_forecasts``: trains a forecaster for each instance using only
  windows that ended before that instance began (no look-ahead).
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .instances import Instance


def previous_window_max(instances: Iterable[Instance]) -> Iterator[Tuple[Instance, Optional[float]]]:
    """Pair each instance with the previous instance's maximum price, the
    prediction used by Sun et al. (2021). The first instance gets ``None``."""
    prev = None
    for inst in instances:
        yield inst, prev
        prev = inst.opt


class LastWindowMax:
    """Forecast = maximum of the ``window`` prices just before the window."""

    name = "last-window-max"
    lookback_windows = 1

    def fit(self, series, starts, window):  # nothing to learn
        return self

    def predict(self, series, start: int, window: int) -> float:
        if start < window:
            raise ValueError("need one full window of history")
        return float(np.max(np.asarray(series)[start - window : start]))


FEATURE_NAMES = (
    "vol_day", "vol_window", "vol_4window",
    "up_window", "down_window", "up_4window", "down_4window",
    "mom_window", "mom_4window", "vol_ratio",
)


def window_features(series, start: int, window: int) -> np.ndarray:
    """Features at time ``start`` using ``series[:start]`` only.

    Volatilities are standard deviations of log returns over the last
    window/7 bars (a "day" for weekly windows), 1 window and 4 windows.
    "up"/"down" are log(max/last) and log(last/min) over those spans, and
    momentum is log(last / price one or four windows ago).
    """
    s = np.asarray(series, dtype=float)
    if start < 4 * window + 1:
        raise ValueError(f"need {4 * window + 1} bars of history, have {start}")
    h = s[start - 4 * window - 1 : start]
    last = h[-1]
    lr = np.diff(np.log(h))
    day = max(2, window // 7)
    vol = lambda k: float(np.std(lr[-k:]))
    w1, w4 = h[-window:], h[-4 * window :]
    f = [
        vol(day), vol(window), vol(4 * window),
        np.log(w1.max() / last), np.log(last / w1.min()),
        np.log(w4.max() / last), np.log(last / w4.min()),
        np.log(last / h[-window - 1]), np.log(last / h[0]),
        vol(day) / max(vol(4 * window), 1e-12),
    ]
    return np.asarray(f, dtype=float)


def peak_target(series, start: int, window: int) -> float:
    """Training target: log(window max / last price before the window)."""
    s = np.asarray(series, dtype=float)
    return float(np.log(s[start : start + window].max() / s[start - 1]))


class GBMPeakForecaster:
    """Gradient-boosted regression of log(window max / last price).

    ``quantile=None`` fits the conditional mean (squared error); a value such
    as 0.3 fits that quantile instead, which biases forecasts low or high.
    """

    lookback_windows = 4

    def __init__(self, quantile: Optional[float] = None, random_state: int = 0, **gbm_kwargs) -> None:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError('GBMPeakForecaster needs scikit-learn: pip install -e ".[ml]"') from e
        params = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                      l2_regularization=1.0, random_state=random_state)
        if quantile is not None:
            if not 0.0 < quantile < 1.0:
                raise ValueError("quantile must be in (0, 1)")
            params.update(loss="quantile", quantile=quantile)
        params.update(gbm_kwargs)
        self.model = HistGradientBoostingRegressor(**params)
        self.quantile = quantile
        self.name = "gbm" if quantile is None else f"gbm-q{quantile:g}"

    def fit(self, series, starts: Sequence[int], window: int) -> "GBMPeakForecaster":
        X = np.stack([window_features(series, t, window) for t in starts])
        y = np.array([peak_target(series, t, window) for t in starts])
        self.model.fit(X, y)
        return self

    def predict(self, series, start: int, window: int) -> float:
        x = window_features(series, start, window)[None, :]
        last = float(np.asarray(series)[start - 1])
        # the window max is at least the first price, which is close to the last one: floor at 0
        return last * float(np.exp(max(0.0, self.model.predict(x)[0])))


def walk_forward_forecasts(
    series,
    instances: Sequence[Instance],
    forecaster_factory,
    window: int,
    *,
    train_stride: Optional[int] = None,
    min_train: int = 50,
    retrain_every: int = 1,
) -> List[Optional[float]]:
    """Forecast each instance's maximum with a model trained only on the past.

    For an instance starting at ``t``, training windows start at
    ``t' = 4*window + 1, ... (every train_stride bars)`` with ``t' + window <= t``,
    so every training target was fully observed before ``t``. Instances with
    fewer than ``min_train`` training windows get ``None``. The model is
    refitted every ``retrain_every`` instances.
    """
    s = np.asarray(series, dtype=float)
    stride = train_stride or max(1, window // 7)
    first = 4 * window + 1
    out: List[Optional[float]] = []
    model, since = None, retrain_every
    for inst in instances:
        t = inst.start
        if t is None:
            raise ValueError("instances must carry their start index (use rolling_windows)")
        if t < first:
            out.append(None)
            continue
        starts = list(range(first, t - window + 1, stride))
        if len(starts) < min_train:
            out.append(None)
            continue
        if model is None or since >= retrain_every:
            model = forecaster_factory().fit(s, starts, window)
            since = 0
        since += 1
        out.append(model.predict(s, t, window))
    return out


def forecast_errors(instances: Sequence[Instance], forecasts: Sequence[Optional[float]]) -> Dict[str, float]:
    """Summary of relative errors (P - max) / max over instances with a forecast."""
    e = np.array([(P - i.opt) / i.opt for i, P in zip(instances, forecasts) if P is not None])
    if len(e) == 0:
        raise ValueError("no forecasts to score")
    return {
        "n": float(len(e)),
        "mape": float(np.mean(np.abs(e))),
        "median_ape": float(np.median(np.abs(e))),
        "bias": float(np.mean(e)),
        "over_rate": float(np.mean(e > 0)),  # over-predictions are what break follow-the-forecast
    }
