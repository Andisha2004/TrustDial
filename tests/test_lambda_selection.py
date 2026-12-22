import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from trustdial import SunOneWay, inject_crash, rolling_windows, gbm_path, run
from trustdial.lambda_selection import (
    Split, best_in_hindsight, fixed, follow_the_leader, hedge, hedge_regret_bound, regret,
)


def rand_eff(seed, T=60, K=5):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.3, 1.0, size=(T, K))


@settings(deadline=None)
@given(st.integers(0, 10_000), st.integers(2, 120), st.integers(2, 11))
def test_hedge_regret_within_bound(seed, T, K):
    e = rand_eff(seed, T, K)
    assert regret(hedge(e), e) <= hedge_regret_bound(T, K) + 1e-9


@settings(deadline=None)
@given(st.integers(0, 10_000))
def test_mixture_ratio_never_worse_than_weighted_parts(seed):
    e = rand_eff(seed)
    sel = hedge(e, eta=2.0)
    weighted = (sel.weights / e).sum(1)  # weighted mean of the parts' ratios
    assert np.all(sel.ratio <= weighted + 1e-12)
    assert np.all(sel.ratio <= (1 / e).max(1) + 1e-12)
    assert np.allclose(sel.weights.sum(1), 1)


@pytest.mark.parametrize("method", [lambda e: hedge(e, eta=1.0), lambda e: follow_the_leader(e, start=2)])
def test_methods_only_use_the_past(method):
    e = rand_eff(1)
    e2 = e.copy()
    e2[30:] = rand_eff(2)[30:]
    a, b = method(e), method(e2)
    assert np.array_equal(a.weights[:31], b.weights[:31])  # week 30's choice uses weeks < 30 only


def test_follow_the_leader_picks_the_past_best():
    e = np.full((10, 3), 0.5)
    e[:, 1] = 0.9
    sel = follow_the_leader(e, start=0, warmup=2)
    assert np.all(sel.weights[:2, 0] == 1) and np.all(sel.weights[2:, 1] == 1)


def test_best_in_hindsight_and_fixed():
    e = rand_eff(3)
    k = int(np.argmax(e.mean(0)))
    assert np.allclose(best_in_hindsight(e).eff, fixed(e, k).eff)
    assert regret(best_in_hindsight(e), e) == pytest.approx(0.0, abs=1e-9)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        hedge(np.array([[0.5, 1.2]]))
    with pytest.raises(ValueError):
        hedge(np.array([0.5, 0.6]))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_revenue_is_weighted_sum(seed):
    rng = np.random.default_rng(seed)
    inst = next(rolling_windows(gbm_path(400, 100.0, 0.02, rng), 400))
    inst = inject_crash(inst, 1.0, rng)
    P = float(inst.prices.max()) * 0.95
    lams, w = [0.0, 0.5, 1.0], [0.2, 0.5, 0.3]
    revs = [run(SunOneWay(l), inst, P).revenue for l in lams]
    split = run(Split([SunOneWay(l) for l in lams], w), inst, P).revenue
    assert split == pytest.approx(float(np.dot(w, revs)), rel=1e-9)
