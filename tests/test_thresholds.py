import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial.thresholds import PiecewiseThreshold, Segment, bisect


def example():
    return PiecewiseThreshold([
        Segment(0.0, 0.3, 1.0, 0.5, 2.0, 0.0),  # 1 + 0.5 e^{2w}
        Segment(0.3, 0.6, 3.0),  # flat (jump up from ~1.91)
        Segment(0.6, 1.0, 1.0, 2.0, 1.5, 0.6),  # 1 + 2 e^{1.5 (w - 0.6)}
    ])


@given(v=st.floats(0.5, 10.0), w=st.floats(0.0, 1.0))
def test_sup_le_matches_brute_force(v, w):
    phi = example()
    grid = np.linspace(w, 1.0, 20001)
    ok = [u for u in grid if phi(u) <= v]
    expected = max(ok) if ok and phi(w) <= v else w
    assert phi.sup_le(v, w) == pytest.approx(expected, abs=1e-4)


def test_integral_matches_numeric():
    phi = example()
    grid = np.linspace(0, 1, 400001)
    numeric = np.trapezoid([phi(u) for u in grid], grid) if hasattr(np, "trapezoid") else np.trapz([phi(u) for u in grid], grid)
    assert phi.integral() == pytest.approx(numeric, rel=1e-4)


def test_rejects_malformed_thresholds():
    with pytest.raises(ValueError):
        PiecewiseThreshold([Segment(0.0, 0.5, 2.0)])  # does not reach 1
    with pytest.raises(ValueError):
        PiecewiseThreshold([Segment(0.0, 0.5, 3.0), Segment(0.5, 1.0, 2.0)])  # decreasing


def test_bisect():
    assert bisect(lambda x: x * x - 2, 0, 2) == pytest.approx(math.sqrt(2), rel=1e-12)
    with pytest.raises(ValueError):
        bisect(lambda x: x * x + 1, -1, 1)


def test_sup_le_does_not_crash_when_value_meets_v_only_within_round_off():
    """Found by Hypothesis on a nearly flat range: value(w0) <= v(1 + rtol) but v < base."""
    from trustdial.thresholds import Segment
    seg = Segment(0.2, 1.0, 1.0, 1e-13, 3.0, 0.2)
    assert seg.sup_le(1.0) == 0.2
