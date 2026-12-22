"""Adversarial verification of Sun et al. (NeurIPS 2021) Pareto-optimal algorithms."""

import math

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from trustdial import (
    FollowForecast, Instance, OneWayThreshold, ReservationPrice, max_search_ratio,
    one_way_trading_ratio, rise_then_crash, run,
)
from trustdial.bounds import one_way_consistency_lower_bound, sun_max_search_tradeoff, sun_one_way_tradeoff
from trustdial.sun2021 import SunMaxSearch, SunOneWay, sun_one_way_threshold

from conftest import RTOL, any_instance

lams = st.floats(0.0, 1.0)
LAM_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]


@st.composite
def instance_and_prediction(draw):
    inst = draw(any_instance())
    u = draw(st.floats(0.0, 1.0))
    return inst, inst.L * inst.theta**u


@st.composite
def instance_with_exact_prediction(draw):
    """An instance whose maximum is exactly the prediction P (the consistency case)."""
    inst = draw(any_instance())
    P = inst.L * inst.theta ** draw(st.floats(0.0, 1.0))
    p = np.minimum(inst.prices, P)
    p[draw(st.integers(0, len(p) - 1))] = P
    return Instance(p, inst.L, inst.U), P


# ----------------------------------------------------------- trade-off curves

@given(st.floats(1.0 + 1e-6, 1e4), lams)
def test_max_search_tradeoff_is_on_the_pareto_frontier(theta, lam):
    eta, gamma = sun_max_search_tradeoff(theta, lam)
    assert eta * gamma == pytest.approx(theta, rel=1e-9)  # Theorem 4.1 lower bound met with equality
    assert eta == pytest.approx(lam * gamma + 1 - lam, rel=1e-9)  # Eq. (5)
    assert 1 - 1e-12 <= eta <= math.sqrt(theta) * (1 + 1e-9)
    assert math.sqrt(theta) <= gamma * (1 + 1e-9) and gamma <= theta * (1 + 1e-9)


@given(st.floats(1.0 + 1e-6, 1e4), lams)
def test_one_way_tradeoff_is_on_the_pareto_frontier(theta, lam):
    eta, gamma = sun_one_way_tradeoff(theta, lam)
    a = one_way_trading_ratio(theta)
    assert eta == pytest.approx(one_way_consistency_lower_bound(theta, gamma), rel=1e-12)
    assert 1 - 1e-9 <= eta <= a * (1 + 1e-9)
    assert a <= gamma * (1 + 1e-9) and gamma <= theta * (1 + 1e-9)


@pytest.mark.parametrize("theta", [1.5, 10.0, 1000.0])
def test_tradeoff_endpoints(theta):
    assert sun_max_search_tradeoff(theta, 0.0) == (1.0, theta)
    assert sun_max_search_tradeoff(theta, 1.0) == pytest.approx((math.sqrt(theta),) * 2)
    assert sun_one_way_tradeoff(theta, 0.0) == pytest.approx((1.0, theta))
    a = one_way_trading_ratio(theta)
    assert sun_one_way_tradeoff(theta, 1.0) == pytest.approx((a, a))


@pytest.mark.parametrize("tradeoff", [sun_max_search_tradeoff, sun_one_way_tradeoff])
def test_more_distrust_means_safer_but_less_consistent(tradeoff):
    curve = [tradeoff(20.0, lam) for lam in np.linspace(0, 1, 51)]
    etas, gammas = np.array(curve).T
    assert np.all(np.diff(etas) >= -1e-12) and np.all(np.diff(gammas) <= 1e-12)


# ----------------------------------------------------------- 1-max-search

@pytest.mark.parametrize("lam", LAM_GRID)
@given(ip=instance_and_prediction())
def test_sun_max_search_is_gamma_robust(lam, ip):
    inst, P = ip
    _, gamma = sun_max_search_tradeoff(inst.theta, lam)
    assert run(SunMaxSearch(lam), inst, prediction=P).ratio <= gamma * (1 + RTOL)


@pytest.mark.parametrize("lam", LAM_GRID)
@given(ip=instance_with_exact_prediction())
def test_sun_max_search_is_eta_consistent(lam, ip):
    inst, P = ip
    eta, _ = sun_max_search_tradeoff(inst.theta, lam)
    assert run(SunMaxSearch(lam), inst, prediction=P).ratio <= eta * (1 + RTOL)


@pytest.mark.parametrize("lam", [0.1, 0.5, 0.9])
def test_sun_max_search_bounds_are_tight(lam):
    L, theta = 1.0, 25.0
    U = theta * L
    eta, gamma = sun_max_search_tradeoff(theta, lam)
    # robustness: P = L*gamma gives Phi = L*gamma; adversary stops just below Phi, then crashes
    inst = Instance(np.array([L * gamma * (1 - 1e-12), L]), L, U)
    assert run(SunMaxSearch(lam), inst, prediction=L * gamma).ratio == pytest.approx(gamma, rel=1e-9)
    # consistency: P = U gives Phi = L*gamma; sell at Phi, then the true max U arrives
    inst = Instance(np.array([L * gamma, U]), L, U)
    assert run(SunMaxSearch(lam), inst, prediction=U).ratio == pytest.approx(eta, rel=1e-9)


@given(ip=instance_and_prediction())
def test_sun_max_search_endpoints_match_week1_rules(ip):
    inst, P = ip
    assert np.array_equal(run(SunMaxSearch(1.0), inst, P).sold, run(ReservationPrice(), inst).sold)
    assert np.array_equal(run(SunMaxSearch(0.0), inst, P).sold, run(FollowForecast(), inst, P).sold)


@pytest.mark.parametrize("lam", [0.25, 0.5, 0.75])
def test_sun_max_search_beats_linear_blend_consistency(lam):
    """Where the naive blend is stuck at sqrt(theta), Sun et al. achieves eta < sqrt(theta)."""
    theta = 100.0
    eta, _ = sun_max_search_tradeoff(theta, lam)
    assert eta < max_search_ratio(theta)
    m = math.sqrt(theta) * (1 - 1e-9)  # the blend's bad case from Week 1
    inst = Instance(np.array([m, 1.0]), 1.0, theta)
    assert run(SunMaxSearch(lam), inst, prediction=m).ratio <= eta * (1 + RTOL)


# ----------------------------------------------------------- one-way trading

@pytest.mark.parametrize("lam", LAM_GRID)
@given(ip=instance_and_prediction())
def test_sun_one_way_is_gamma_robust(lam, ip):
    inst, P = ip
    _, gamma = sun_one_way_tradeoff(inst.theta, lam)
    assert run(SunOneWay(lam), inst, prediction=P).ratio <= gamma * (1 + RTOL)


@pytest.mark.parametrize("lam", LAM_GRID)
@given(ip=instance_with_exact_prediction())
def test_sun_one_way_is_eta_consistent(lam, ip):
    inst, P = ip
    eta, _ = sun_one_way_tradeoff(inst.theta, lam)
    assert run(SunOneWay(lam), inst, prediction=P).ratio <= eta * (1 + RTOL)


@given(L=st.floats(0.5, 1e4), theta=st.floats(1.0 + 1e-6, 500.0), lam=lams, u=st.floats(0, 1))
def test_sun_one_way_threshold_is_well_formed(L, theta, lam, u):
    U = L * theta
    P = L * theta**u
    phi = sun_one_way_threshold(L, U, P, lam)
    ws = np.linspace(0, 1, 201)
    vals = np.array([phi(w) for w in ws])
    assert np.all(np.diff(vals) >= -1e-9 * U)  # non-decreasing
    assert vals.min() >= L * (1 - 1e-9) and vals.max() <= U * (1 + 1e-9)
    assert phi(1.0) == pytest.approx(U, rel=1e-9) or phi(1.0) == pytest.approx(P, rel=1e-9)


@pytest.mark.parametrize("theta", [2.0, 10.0, 100.0])
@pytest.mark.parametrize("lam", [0.2, 0.5, 0.8])
def test_sun_one_way_bounds_are_nearly_tight(theta, lam):
    """Grid of predictions and rise-then-crash peaks gets within 1% of gamma and eta."""
    L, U = 1.0, theta
    eta, gamma = sun_one_way_tradeoff(theta, lam)
    rob = con = 0.0
    for P in np.geomspace(L, U, 13):
        for peak in np.geomspace(L, U, 25):
            rob = max(rob, run(SunOneWay(lam), rise_then_crash(L, U, peak, n_rise=400), P).ratio)
        con = max(con, run(SunOneWay(lam), rise_then_crash(L, U, P, n_rise=400), P).ratio)
    assert rob <= gamma * (1 + RTOL) and con <= eta * (1 + RTOL)
    assert rob >= 0.99 * gamma and con >= 0.99 * eta


@given(ip=instance_and_prediction())
def test_sun_one_way_endpoints_match_week1_rules(ip):
    inst, P = ip
    np.testing.assert_allclose(run(SunOneWay(1.0), inst, P).sold, run(OneWayThreshold(), inst).sold, atol=1e-9)
    # lam = 0 sells everything at the first price >= P. OTA tolerates a 1e-12 relative
    # round-off at ties, so skip paths with a price within 1e-9 of P (measure zero).
    assume(np.all(np.abs(inst.prices - P) > 1e-9 * P))
    np.testing.assert_allclose(run(SunOneWay(0.0), inst, P).sold, run(FollowForecast(), inst, P).sold, atol=1e-9)


@pytest.mark.parametrize("lam", [0.3, 0.6])
def test_pareto_optimal_rule_is_brittle(lam):
    """Angelopoulos et al. (2024): a tiny error can cost the full robustness bound.

    Predict P = U; the true peak is 0.01% lower and then the price crashes.
    The exact-prediction ratio is <= eta, but this near-miss lands at ~gamma.
    """
    theta = 10.0
    L, U = 1.0, theta
    eta, gamma = sun_one_way_tradeoff(theta, lam)
    exact = run(SunOneWay(lam), rise_then_crash(L, U, U, n_rise=2000), prediction=U).ratio
    near = run(SunOneWay(lam), rise_then_crash(L, U, U * (1 - 1e-4), n_rise=2000), prediction=U).ratio
    assert exact <= eta * (1 + RTOL)
    assert near >= 0.99 * gamma and near > 3 * exact


def test_predictions_outside_range_are_clipped():
    inst = Instance(np.array([2.0, 3.0, 1.0]), 1.0, 4.0)
    for alg in (SunMaxSearch(0.5), SunOneWay(0.5)):
        assert run(alg, inst, prediction=99.0).sold.tolist() == run(alg, inst, prediction=4.0).sold.tolist()
        with pytest.raises(ValueError):
            run(alg, inst)  # no prediction


@pytest.mark.parametrize("lam", [0.1, 0.3, 0.5, 0.7, 0.9])
@pytest.mark.parametrize("L,U", [(74.625, 1492.5), (3.0, 54.0), (63.0, 6300.0), (3.0, 15.0), (11.0, 2199.9999999999995)])
def test_regression_sells_everything_at_exact_predicted_peak(lam, L, U):
    """Found by Hypothesis: with P = U and the path [U, L], round-off where the
    threshold pieces meet stopped OTA from selling at U (ratio ~theta instead of <= eta)."""
    inst = Instance(np.array([U, L]), L, U)
    eta, _ = sun_one_way_tradeoff(U / L, lam)
    assert run(SunOneWay(lam), inst, prediction=U).ratio <= eta * (1 + RTOL)
