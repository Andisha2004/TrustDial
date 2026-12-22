"""Checks against El-Yaniv, Fiat, Karp & Turpin (Algorithmica 2001), read in full.

The paper's optimal one-way rule is *threat-based* (its Section 4, Eqs. 8 and 10):
on each new high it sells just enough to stay r-competitive if the price then
dropped to m for good. Our ``OneWayThreshold`` is a different rule (the
exponential threshold form of Sun et al.) with the same optimal ratio, so these
tests compare our bound with the paper's numbers and with a small reference
copy of the paper's own rule, written here from the paper's equations.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from trustdial import Instance, OneWayThreshold, ReservationPrice, run
from trustdial.bounds import max_search_ratio, one_way_trading_ratio


# Table 1 of the paper (unknown duration, m and M known), to its two decimals.
TABLE_1 = {
    1.5: (1.22, 1.15), 2: (1.41, 1.28), 4: (2.00, 1.60),
    8: (2.82, 1.97), 16: (4.00, 2.38), 32: (5.65, 2.83),
}


@pytest.mark.parametrize("phi", sorted(TABLE_1))
def test_matches_table_1(phi):
    rpp, threat = TABLE_1[phi]
    # The table sometimes truncates (sqrt(8) = 2.828 is printed 2.82, 1.157 as 1.15)
    # and sometimes rounds (1.278 as 1.28): each printed value is one of the two.
    for ours, printed in ((max_search_ratio(phi), rpp), (one_way_trading_ratio(phi), threat)):
        assert printed in (math.floor(ours * 100) / 100, round(ours, 2))


@given(st.floats(1.0 + 1e-6, 1e6))
def test_alpha_star_is_the_root_of_eq_29(phi):
    """r_inf(m, M) solves r = ln((M - m) / (m (r - 1))) (paper, Eq. 29)."""
    r = one_way_trading_ratio(phi)
    assert r == pytest.approx(math.log((phi - 1.0) / (r - 1.0)), rel=1e-9)


def threat_based_sales(prices, m, r):
    """The paper's threat-based rule (Eqs. 8 and 10); leftover sold on the last day."""
    sold, best, out = 0.0, None, []
    for p in prices:
        amt = 0.0
        if p > r * m and (best is None or p > best):
            if best is None or best <= r * m:          # first trade (Eq. 8)
                amt = (p - r * m) / (r * (p - m))
            else:                                        # later trades (Eq. 10)
                amt = (p - best) / (r * (p - m))
            amt = min(amt, 1.0 - sold)
            best = p
        elif best is not None and p > best:
            best = p
        sold += amt
        out.append(amt)
    out[-1] += 1.0 - sold
    return np.array(out)


def test_threat_based_spends_one_kth_on_the_worst_sequence():
    """Lemma 7: against the worst k-day sequence, the rule spends 1/k each day."""
    m, M, k = 1.0, 4.0, 6
    # r^(k) from Eq. 21 by bisection, then p1 from Eq. 23 and the rest from Eq. 20.
    f = lambda r: r - k * (1 - (m * (r - 1) / (M - m)) ** (1 / k))
    lo, hi = 1.0 + 1e-12, M / m
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    r = (lo + hi) / 2
    p = [m * r * (k - 1) / (k - r)]
    q = ((p[0] - m) / (M - m)) ** (1 / (k - 1))
    for _ in range(k - 1):
        p.append((p[-1] - m * (1 - q)) / q)
    assert p[-1] == pytest.approx(M, rel=1e-9)
    s = threat_based_sales(p, m, r)
    assert s == pytest.approx(np.full(k, 1 / k), abs=1e-9)


@settings(max_examples=300)
@given(st.floats(1.05, 50.0), st.lists(st.floats(0.0, 1.0), min_size=1, max_size=60))
def test_threat_based_and_ours_share_the_optimal_bound(phi, u):
    """Both the paper's rule and ours stay within r_inf on any path in [m, M]."""
    m, M = 1.0, phi
    prices = m + (M - m) * np.array(u)
    inst = Instance(prices, m, M)
    r = one_way_trading_ratio(phi)
    s = threat_based_sales(prices, m, r)
    assert s.min() >= -1e-12 and s.sum() == pytest.approx(1.0)
    assert prices.max() / float(s @ prices) <= r * (1 + 1e-9)
    assert run(OneWayThreshold(), inst).ratio <= r * (1 + 1e-9)


def test_reservation_price_is_the_balance_point():
    """Section 3: sqrt(Mm) balances the two worst cases M/p = p/m."""
    m, M = 2.0, 50.0
    p = math.sqrt(M * m)
    assert M / p == pytest.approx(p / m)
    worst_above = run(ReservationPrice(), Instance(np.array([p, M]), m, M)).ratio
    worst_below = run(ReservationPrice(), Instance(np.array([p * (1 - 1e-12), m]), m, M)).ratio
    assert worst_above == pytest.approx(math.sqrt(M / m))
    assert worst_below == pytest.approx(math.sqrt(M / m), rel=1e-9)
