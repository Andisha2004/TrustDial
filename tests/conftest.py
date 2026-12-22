import numpy as np
from hypothesis import settings, strategies as st

from trustdial import Instance

settings.register_profile("default", max_examples=300, deadline=None)
settings.register_profile("ci-heavy", max_examples=3000, deadline=None)
settings.load_profile("default")

RTOL = 1e-9  # numerical slack on proven bounds

bounds_st = st.tuples(
    st.floats(min_value=0.5, max_value=1e5, allow_nan=False, allow_infinity=False),  # L
    st.floats(min_value=1.0 + 1e-6, max_value=200.0, allow_nan=False),  # theta
)


@st.composite
def instances(draw, min_len=1, max_len=60):
    """Arbitrary price paths inside [L, U] (uniform on log scale)."""
    L, theta = draw(bounds_st)
    U = L * theta
    us = draw(st.lists(st.floats(0.0, 1.0), min_size=min_len, max_size=max_len))
    prices = np.clip(L * theta ** np.asarray(us, dtype=float), L, U)
    return Instance(prices, L, U)


@st.composite
def adversarial_instances(draw):
    """Structured worst cases: rise (possibly with dips) to a peak, then crash."""
    L, theta = draw(bounds_st)
    U = L * theta
    peak_u = draw(st.floats(0.0, 1.0))
    n_up = draw(st.integers(1, 80))
    crash_u = draw(st.floats(0.0, 1.0)) * peak_u  # crash somewhere below the peak
    rise = L * theta ** (peak_u * np.linspace(0, 1, n_up))
    tail_len = draw(st.integers(1, 5))
    tail = np.full(tail_len, L * theta**crash_u)
    prices = np.clip(np.concatenate([rise, tail]), L, U)
    return Instance(prices, L, U)


def any_instance():
    return st.one_of(instances(), adversarial_instances())
