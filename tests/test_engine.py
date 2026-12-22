"""The engine must enforce the online model: full conversion, no overselling,
forced liquidation at the last price."""

import numpy as np
import pytest
from hypothesis import given

from trustdial import Instance, run
from trustdial.core import OnlineAlgorithm

from conftest import any_instance


class SellFixed(OnlineAlgorithm):
    """Test helper: tries to sell a fixed amount every step."""

    def __init__(self, amount):
        self.amount = amount
        self.name = f"sell-{amount}"

    def reset(self, L, U, horizon, prediction=None):
        self.seen = []

    def step(self, price):
        self.seen.append(price)
        return self.amount


@pytest.mark.parametrize("amount", [0.0, 0.01, 0.3, 1.0, 5.0, -2.0])
@given(inst=any_instance())
def test_always_sells_exactly_one_unit(amount, inst):
    ex = run(SellFixed(amount), inst)
    assert np.all(ex.sold >= 0)
    assert ex.sold.sum() == pytest.approx(1.0, abs=1e-12)
    assert inst.L * (1 - 1e-12) <= ex.revenue <= inst.U * (1 + 1e-12)
    assert ex.ratio >= 1.0 - 1e-12


def test_engine_clips_overselling():
    ex = run(SellFixed(5.0), Instance(np.array([3.0, 4.0]), 1.0, 5.0))
    np.testing.assert_allclose(ex.sold, [1.0, 0.0])


def test_forced_liquidation_at_last_price():
    ex = run(SellFixed(0.0), Instance(np.array([1.0, 1.2, 1.1]), 1.0, 4.0))
    assert ex.forced == 1.0 and ex.revenue == pytest.approx(1.1)


def test_algorithm_sees_prices_in_order_and_stops_when_sold_out():
    alg = SellFixed(0.5)
    run(alg, Instance(np.array([2.0, 3.0, 4.0, 5.0]), 1.0, 5.0))
    assert alg.seen == [2.0, 3.0]  # sold out after two steps; never shown the rest


def test_non_finite_amount_is_rejected():
    with pytest.raises(ValueError):
        run(SellFixed(float("nan")), Instance(np.array([2.0]), 1.0, 5.0))
