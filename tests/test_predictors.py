import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from trustdial import gbm_path, rolling_windows
from trustdial.predictors import (
    LastWindowMax, forecast_errors, peak_target, walk_forward_forecasts, window_features,
)

W = 50


def series(n=W * 40, seed=0):
    return gbm_path(n, 100.0, 0.01, np.random.default_rng(seed))


@given(seed=st.integers(0, 1000), t=st.integers(4 * W + 1, 30 * W))
@settings(max_examples=50)
def test_features_never_look_ahead(seed, t):
    s = series(seed=seed)
    f = window_features(s, t, W)
    s2 = s.copy()
    s2[t:] = np.random.default_rng(seed + 1).uniform(1, 1000, len(s) - t)  # rewrite the future
    np.testing.assert_array_equal(f, window_features(s2, t, W))
    assert LastWindowMax().predict(s, t, W) == LastWindowMax().predict(s2, t, W)


def test_feature_history_requirement():
    with pytest.raises(ValueError):
        window_features(series(), 4 * W, W)


class Spy:
    """Records which training windows a forecaster was given."""

    log = []

    def fit(self, s, starts, window):
        Spy.log.append(list(starts))
        return self

    def predict(self, s, start, window):
        return 1.0


def test_walk_forward_trains_only_on_finished_windows():
    s = series()
    insts = list(rolling_windows(s, W))
    Spy.log = []
    preds = walk_forward_forecasts(s, insts, Spy, W, train_stride=5, min_train=3)
    used = [i for i, p in zip(insts, preds) if p is not None]
    assert len(used) == len(Spy.log) > 0
    for inst, starts in zip(used, Spy.log):
        assert max(starts) + W <= inst.start  # every training target ended before the instance began


def test_last_window_max_matches_previous_instance():
    s = series()
    insts = list(rolling_windows(s, W))
    for a, b in zip(insts, insts[1:]):
        assert LastWindowMax().predict(s, b.start, W) == pytest.approx(a.opt)


def test_forecast_errors():
    s = np.arange(1.0, 401.0)
    insts = list(rolling_windows(s, 100))
    err = forecast_errors(insts, [None, insts[1].opt * 1.1, insts[2].opt * 0.9, insts[3].opt])
    assert err["n"] == 3 and err["mape"] == pytest.approx(0.2 / 3) and err["over_rate"] == pytest.approx(1 / 3)


def test_gbm_learns_a_volatility_signal():
    """Synthetic regime-switching prices: in a volatile regime the week's peak sits
    further above the last price. The walk-forward GBM must learn to forecast a
    larger relative peak when the previous window was volatile."""
    pytest.importorskip("sklearn")
    from trustdial.predictors import GBMPeakForecaster

    rng = np.random.default_rng(3)
    regime = [0]
    for _ in range(199):  # persistent regimes: stay with probability 0.9 per window
        regime.append(regime[-1] if rng.random() < 0.9 else 1 - regime[-1])
    vols = np.repeat(np.array([0.002, 0.02])[regime], W)
    s = 100 * np.exp(np.cumsum(rng.standard_normal(len(vols)) * vols))
    insts = list(rolling_windows(s, W))
    gbm = walk_forward_forecasts(s, insts, lambda: GBMPeakForecaster(), W, train_stride=10, min_train=100, retrain_every=10)
    rel = {0: [], 1: []}
    for k, (inst, P) in enumerate(zip(insts, gbm)):
        if P is not None and regime[k - 1] == regime[k]:
            rel[regime[k]].append(np.log(P / s[inst.start - 1]))
    assert len(rel[0]) > 10 and len(rel[1]) > 10
    assert np.mean(rel[1]) > 2 * np.mean(rel[0])
    assert forecast_errors(insts, gbm)["n"] > 50


def test_gbm_quantile_shifts_forecasts_down():
    pytest.importorskip("sklearn")
    from trustdial.predictors import GBMPeakForecaster

    s = series(W * 60, seed=4)
    starts = list(range(4 * W + 1, 50 * W, 7))
    lo = GBMPeakForecaster(quantile=0.2).fit(s, starts, W)
    hi = GBMPeakForecaster(quantile=0.8).fit(s, starts, W)
    ts = range(50 * W + W, 59 * W, W)
    assert np.mean([lo.predict(s, t, W) for t in ts]) < np.mean([hi.predict(s, t, W) for t in ts])
    with pytest.raises(ValueError):
        GBMPeakForecaster(quantile=1.5)
