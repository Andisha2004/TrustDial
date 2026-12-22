"""Adversarial verification of the one-way trading threshold guarantee."""

import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial import Instance, OneWayThreshold, max_search_ratio, one_way_trading_ratio, rise_then_crash, run

from conftest import RTOL, any_instance


@given(inst=any_instance())
def test_threshold_is_alpha_star_competitive(inst):
    """Ratio <= alpha* = 1 + W((theta-1)/e) on every path in [L, U]."""
    assert run(OneWayThreshold(), inst).ratio <= one_way_trading_ratio(inst.theta) * (1 + RTOL)


@given(inst=any_instance(), data=st.data())
def test_threshold_bound_survives_reordering_and_repeats(inst, data):
    """Shuffles and repeated prices are still in [L, U], so the bound must hold."""
    perm = data.draw(st.permutations(list(range(len(inst.prices)))))
    p = np.repeat(inst.prices[perm], data.draw(st.integers(1, 3)))
    assert run(OneWayThreshold(), Instance(p, inst.L, inst.U)).ratio <= one_way_trading_ratio(inst.theta) * (1 + RTOL)


@pytest.mark.parametrize("theta", [2.0, 10.0, 100.0])
def test_threshold_bound_is_tight(theta):
    """A finely discretised rise to any peak in [alpha*L, U] then crash to L approaches alpha*."""
    L, U = 1.0, theta
    a = one_way_trading_ratio(theta)
    worst = 0.0
    for peak in np.geomspace(a * L, U, 9):
        inst = rise_then_crash(L, U, peak=peak, n_rise=20000)
        worst = max(worst, run(OneWayThreshold(), inst).ratio)
    assert worst <= a * (1 + RTOL)
    assert worst >= a * (1 - 1e-3)


def test_threshold_curve_endpoints():
    alg = OneWayThreshold()
    alg.reset(5.0, 80.0, 10)
    assert alg.phi(0.0) == pytest.approx(alg.alpha * 5.0)
    assert alg.phi(1.0) == pytest.approx(80.0)
    for w in np.linspace(0, 1, 11):
        assert alg.phi_inv(alg.phi(w)) == pytest.approx(w, abs=1e-9)


@pytest.mark.parametrize("theta", [1.5, 10.0, 100.0])
def test_one_way_beats_max_search_worst_case(theta):
    assert one_way_trading_ratio(theta) < max_search_ratio(theta)


def test_monotone_rise_to_U_sells_everything_by_U():
    inst = Instance(np.geomspace(1.0, 50.0, 500), 1.0, 50.0)
    ex = run(OneWayThreshold(), inst)
    assert ex.forced == pytest.approx(0.0, abs=1e-12)
