"""Adversarial verification of 1-max-search guarantees."""

import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial import (
    FollowForecast, Instance, LinearBlendReservation, ReservationPrice,
    linear_blend_robustness, max_search_ratio, rise_then_crash, run,
)

from conftest import RTOL, any_instance


@given(inst=any_instance())
def test_reservation_price_is_sqrt_theta_competitive(inst):
    """El-Yaniv et al. 2001: ratio <= sqrt(theta) on every path in [L, U]."""
    assert run(ReservationPrice(), inst).ratio <= max_search_ratio(inst.theta) * (1 + RTOL)


@pytest.mark.parametrize("theta", [1.5, 4.0, 25.0, 100.0])
def test_reservation_price_bound_is_tight(theta):
    """The bound is attained: just below sqrt(LU) then crash, or sell at sqrt(LU) before a spike to U."""
    L, U = 10.0, 10.0 * theta
    r = math.sqrt(L * U)
    below = Instance(np.array([r * (1 - 1e-9), L]), L, U)
    spike = Instance(np.array([r, U]), L, U)
    for inst in (below, spike):
        assert run(ReservationPrice(), inst).ratio == pytest.approx(math.sqrt(theta), rel=1e-6)


@given(inst=any_instance())
def test_follow_forecast_is_one_consistent(inst):
    """With the exact maximum as prediction, follow-the-forecast is optimal."""
    assert run(FollowForecast(), inst, prediction=inst.opt).ratio == pytest.approx(1.0)


@given(inst=any_instance(), u=st.floats(0, 1))
def test_follow_forecast_is_theta_robust(inst, u):
    P = inst.L * inst.theta**u
    assert run(FollowForecast(), inst, prediction=P).ratio <= inst.theta * (1 + RTOL)


@pytest.mark.parametrize("theta", [4.0, 25.0, 100.0])
@pytest.mark.parametrize("rel_err", [1e-3, 1e-6])
def test_follow_forecast_is_brittle(theta, rel_err):
    """A tiny over-prediction pushes the ratio to ~theta (the paper's motivating failure)."""
    L, U = 1.0, theta
    inst = rise_then_crash(L, U, peak=U, n_rise=50)
    P = U * (1 + rel_err)  # never reached: holds and dumps at L
    assert run(FollowForecast(), inst, prediction=P).ratio == pytest.approx(theta)


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
@given(inst=any_instance(), u=st.floats(0, 1))
def test_linear_blend_robustness_bound(lam, inst, u):
    """Sun et al. 2021 Prop. 3.1: robustness lam*sqrt(theta) + (1-lam)*theta for any prediction."""
    P = inst.L * inst.theta**u
    r = run(LinearBlendReservation(lam), inst, prediction=P).ratio
    assert r <= linear_blend_robustness(inst.theta, lam) * (1 + RTOL)


@pytest.mark.parametrize("lam", [0.25, 0.5, 0.75, 1.0])
@given(inst=any_instance())
def test_linear_blend_consistency_is_only_sqrt_theta(lam, inst):
    """Prop. 3.1: with a perfect prediction the blend is still only sqrt(theta)-consistent."""
    r = run(LinearBlendReservation(lam), inst, prediction=inst.opt).ratio
    assert r <= max_search_ratio(inst.theta) * (1 + RTOL)


@pytest.mark.parametrize("lam", [0.25, 0.5, 0.75])
def test_linear_blend_robustness_is_tight(lam):
    theta, L = 49.0, 2.0
    U = L * theta
    Phi = lam * math.sqrt(L * U) + (1 - lam) * U  # prediction P = U
    inst = Instance(np.array([Phi * (1 - 1e-9), L]), L, U)
    r = run(LinearBlendReservation(lam), inst, prediction=U).ratio
    assert r == pytest.approx(linear_blend_robustness(theta, lam), rel=1e-6)


@pytest.mark.parametrize("lam", [0.01, 0.25, 0.5, 1.0])
def test_linear_blend_gains_no_consistency(lam):
    """Even with a perfect prediction, any lam > 0 can be forced to ~sqrt(theta).

    True max m sits just below sqrt(LU) and the prediction is exactly m. The blended
    threshold lam*sqrt(LU) + (1-lam)*m is above m, so it never sells and dumps at L.
    """
    L, theta = 1.0, 100.0
    U = L * theta
    m = math.sqrt(L * U) * (1 - 1e-9)
    inst = Instance(np.array([m, L]), L, U)
    r = run(LinearBlendReservation(lam), inst, prediction=m).ratio
    assert r == pytest.approx(math.sqrt(theta), rel=1e-6)
    assert run(FollowForecast(), inst, prediction=m).ratio == pytest.approx(1.0)  # lam = 0 is perfect here
