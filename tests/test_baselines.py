"""TWAP baseline and properties shared by every Week-1 algorithm."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial import (
    TWAP, FollowForecast, Instance, LinearBlendReservation, OneWayThreshold, ReservationPrice, run,
)

from conftest import RTOL, any_instance

PREDICTION_FREE = [ReservationPrice, OneWayThreshold, TWAP]


@given(inst=any_instance())
def test_twap_ratio_is_max_over_mean(inst):
    ex = run(TWAP(), inst)
    assert ex.ratio == pytest.approx(inst.opt / inst.prices.mean(), rel=1e-9)
    assert ex.ratio <= inst.theta * (1 + RTOL)


def test_twap_has_no_guarantee_beyond_theta():
    """One spike to U among N prices at L: ratio -> theta as N grows."""
    N, theta = 10_000, 50.0
    p = np.full(N, 1.0)
    p[N // 2] = theta
    assert run(TWAP(), Instance(p, 1.0, theta)).ratio > 0.99 * theta


@pytest.mark.parametrize("alg_cls", PREDICTION_FREE)
@given(inst=any_instance())
def test_every_algorithm_sells_one_unit(alg_cls, inst):
    ex = run(alg_cls(), inst)
    assert np.all(ex.sold >= 0) and ex.sold.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "make", [ReservationPrice, OneWayThreshold, FollowForecast, lambda: LinearBlendReservation(0.5)]
)
@given(inst=any_instance(), data=st.data())
def test_no_lookahead(make, inst, data):
    """Decisions on a prefix cannot depend on prices that come later
    (guaranteed rules must not use the horizon either)."""
    n = len(inst.prices)
    k = data.draw(st.integers(1, n))
    future = data.draw(st.lists(st.floats(0, 1), min_size=1, max_size=10))
    alt = np.clip(np.concatenate([inst.prices[:k], inst.L * inst.theta ** np.asarray(future)]), inst.L, inst.U)
    P = data.draw(st.floats(0, 1).map(lambda u: inst.L * inst.theta**u))
    a = run(make(), inst, prediction=P).sold
    b = run(make(), Instance(alt, inst.L, inst.U), prediction=P).sold
    np.testing.assert_allclose(a[: k - 1], b[: k - 1], atol=1e-15)


def test_prediction_required():
    inst = Instance(np.array([2.0]), 1.0, 4.0)
    for alg in (FollowForecast(), LinearBlendReservation(0.5)):
        with pytest.raises(ValueError):
            run(alg, inst)
