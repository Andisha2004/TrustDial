import math

import pytest
from hypothesis import given, strategies as st

from trustdial.bounds import lambert_w0, linear_blend_robustness, max_search_ratio, one_way_trading_ratio


@given(st.floats(0, 1e8))
def test_lambert_w0_inverts(x):
    w = lambert_w0(x)
    assert w * math.exp(w) == pytest.approx(x, rel=1e-10, abs=1e-12)


@given(st.floats(1.0 + 1e-9, 1e6))
def test_alpha_star_solves_defining_equation(theta):
    a = one_way_trading_ratio(theta)
    # (alpha - 1) * e^alpha = theta - 1
    assert (a - 1) * math.exp(a) == pytest.approx(theta - 1, rel=1e-9)


@given(st.floats(1.0 + 1e-6, 1e6))
def test_one_way_beats_max_search_and_is_logarithmic(theta):
    a = one_way_trading_ratio(theta)
    assert 1.0 <= a <= max_search_ratio(theta) + 1e-12
    assert a <= 1.0 + math.log(theta) + 1e-12


def test_theta_one_is_trivial():
    assert max_search_ratio(1.0) == 1.0 and one_way_trading_ratio(1.0) == 1.0


@given(st.floats(1.0, 1e4), st.floats(0, 1))
def test_linear_blend_robustness_interpolates(theta, lam):
    r = linear_blend_robustness(theta, lam)
    assert math.sqrt(theta) - 1e-9 <= r <= theta + 1e-9


def test_bad_inputs():
    with pytest.raises(ValueError):
        max_search_ratio(0.5)
    with pytest.raises(ValueError):
        linear_blend_robustness(2.0, 1.5)
