import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial import Instance, gbm_instance, inject_crash, previous_window_max, rise_then_crash, rolling_windows


def test_rolling_windows_oracle_and_trailing():
    s = np.arange(1, 101, dtype=float)
    ws = list(rolling_windows(s, 10))
    assert len(ws) == 10 and all(w.in_range() for w in ws)
    assert ws[3].L == 31 and ws[3].U == 40
    tr = list(rolling_windows(s, 10, bounds="trailing", lookback=2, margin=0.1))
    assert tr[0].start == 20
    assert tr[0].L == pytest.approx(1 / 1.1) and tr[0].U == pytest.approx(20 * 1.1)
    assert tr[0].range_violations() > 0  # trending series breaks trailing bounds
    assert all(w.in_range() for w in rolling_windows(s, 10, bounds="trailing", clip=True))


def test_rolling_windows_rejects_bad_series():
    with pytest.raises(ValueError):
        list(rolling_windows([1.0, -1.0, 2.0], 2))


@given(seed=st.integers(0, 2**32 - 1), prob=st.floats(0, 1))
def test_crash_injection(seed, prob):
    rng = np.random.default_rng(seed)
    inst = gbm_instance(100, 100.0, 0.01, np.random.default_rng(seed))
    out = inject_crash(inst, prob, rng, tail_frac=0.1)
    if out is inst:
        return
    assert np.all(out.prices[-10:] == inst.L)
    np.testing.assert_array_equal(out.prices[:-10], inst.prices[:-10])
    assert out.in_range()


def test_crash_probability_extremes():
    rng = np.random.default_rng(0)
    inst = gbm_instance(50, 10.0, 0.02, rng)
    assert inject_crash(inst, 0.0, rng) is inst
    assert inject_crash(inst, 1.0, rng).prices[-1] == inst.L


def test_previous_window_max():
    ws = list(rolling_windows(np.arange(1, 31, dtype=float), 10))
    pairs = list(previous_window_max(ws))
    assert pairs[0][1] is None and pairs[1][1] == 10 and pairs[2][1] == 20


def test_instance_validation():
    with pytest.raises(ValueError):
        Instance(np.array([]), 1.0, 2.0)
    with pytest.raises(ValueError):
        Instance(np.array([1.0]), 2.0, 1.0)
    inst = Instance(np.array([0.5, 3.0]), 1.0, 2.0)
    assert not inst.in_range() and inst.range_violations() == 2
    assert inst.clipped().in_range() and inst.theta == 2.0


def test_rise_then_crash_shape():
    inst = rise_then_crash(1.0, 10.0, peak=5.0, n_rise=50, n_after=3)
    assert len(inst.prices) == 53 and inst.opt == pytest.approx(5.0)
    assert np.all(np.diff(inst.prices[:50]) > 0) and np.all(inst.prices[50:] == 1.0)


def test_crash_of_only_the_last_price_matches_sun_et_al():
    """tail_frac=0 is Sun et al.'s stress test: only the last time slot drops to L."""
    inst = Instance(np.linspace(2.0, 9.0, 50), 1.0, 10.0)
    out = inject_crash(inst, 1.0, np.random.default_rng(0), tail_frac=0.0)
    assert out.prices[-1] == 1.0
    assert np.array_equal(out.prices[:-1], inst.prices[:-1])
