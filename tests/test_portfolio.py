"""Property tests for RAM (Zhang, Zhao & Zomaya, NeurIPS 2025, Theorem 2.1)."""

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from trustdial.portfolio import (
    adversarial_rankings, best_asset_in_hindsight, best_switching_in_hindsight, buy_and_hold,
    consistency_floor, constant_rebalanced, geometric_mean_benchmark, noisy_rankings,
    momentum_rankings, perfect_rankings, ram, ranking_accuracy, ranking_features,
    relatives_from_closes, trust_split, trust_split_floor,
)

RTOL = 1e-9


@st.composite
def markets(draw, max_n=40, max_m=6):
    """Price relatives in [0.2, 5] on a log scale, plus any rankings."""
    n = draw(st.integers(1, max_n))
    m = draw(st.integers(1, max_m))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    spread = draw(st.sampled_from([0.01, 0.1, 0.5, 1.6]))
    x = np.exp(np.clip(rng.normal(0, spread, size=(n, m)), -1.6, 1.6))
    if draw(st.booleans()):  # ties: some assets move identically
        x[:, -1] = x[:, 0]
    return x, rng


def random_rankings(rng, n, m):
    return np.array([rng.permutation(m) for _ in range(n)])


def pot_wealth(x, rankings):
    """Independent re-derivation: m equal pots; pot k gets the k-th ranked asset."""
    n, m = x.shape
    pots = np.full(m, 1.0 / m)
    for i in range(n):
        order = np.argsort(-pots, kind="stable")  # pots, largest first
        assigned = np.empty(m, dtype=int)
        assigned[order] = rankings[i]
        pots = pots * x[i, assigned]
    return pots.sum()


# ------------------------------------------------------------------ Theorem 2.1

@given(markets())
def test_robust_any_ranking_beats_geometric_mean(mk):
    x, rng = mk
    n, m = x.shape
    gm = geometric_mean_benchmark(x)
    for r in (random_rankings(rng, n, m), adversarial_rankings(x), perfect_rankings(x)):
        assert ram(x, r).final >= gm * (1 - RTOL)


@given(markets())
def test_consistent_perfect_ranking_earns_a_mth_of_opt(mk):
    x, _ = mk
    assert ram(x, perfect_rankings(x)).final >= consistency_floor(x) * (1 - RTOL)


@given(markets())
def test_perfect_ranking_wealth_identity(mk):
    """With a perfect ranking, pot k always holds the k-th best asset (the proof's equality)."""
    x, _ = mk
    m = x.shape[1]
    sorted_paths = -np.sort(-x, axis=1)  # column k = k-th largest return each period
    expected = np.prod(sorted_paths, axis=0).sum() / m
    assert math.isclose(ram(x, perfect_rankings(x)).final, expected, rel_tol=1e-9)


@given(markets())
def test_matches_pot_rederivation(mk):
    x, rng = mk
    r = random_rankings(rng, *x.shape)
    assert math.isclose(ram(x, r).final, pot_wealth(x, r), rel_tol=1e-9)


def test_robust_bound_is_tight():
    """Two assets that swap a gain and a loss, ranked backwards: RAM earns exactly the GM."""
    x = np.array([[2.0, 0.5], [0.5, 2.0]] * 3)
    run = ram(x, adversarial_rankings(x))
    assert math.isclose(run.final, geometric_mean_benchmark(x), rel_tol=1e-12)
    assert math.isclose(run.final, 1.0, rel_tol=1e-12)


def test_consistency_floor_is_tight_in_the_limit():
    """One asset doubles every period, the rest halve: RAM -> OPT / m as n grows."""
    for m in (2, 3, 5):
        x = np.full((30, m), 0.5)
        x[:, 0] = 2.0
        ratio = ram(x, perfect_rankings(x)).final / best_switching_in_hindsight(x)
        assert math.isclose(ratio, 1 / m + (m - 1) / m * 4.0 ** -30, rel_tol=1e-12)


# ------------------------------------------------------------------ mechanics

@given(markets())
def test_weights_stay_on_simplex_and_wealth_is_product(mk):
    x, rng = mk
    run = ram(x, random_rankings(rng, *x.shape))
    assert np.all(run.weights >= 0)
    assert np.allclose(run.weights.sum(axis=1), 1)
    growth = (run.weights * x).sum(axis=1)
    assert np.allclose(run.wealth, np.cumprod(growth), rtol=1e-12)


@given(markets())
def test_ram_only_permutes_weights(mk):
    """RAM's only trade is a swap: the held weights are the drifted weights, reordered."""
    x, rng = mk
    run = ram(x, random_rankings(rng, *x.shape))
    for i in range(1, x.shape[0]):
        drifted = run.weights[i - 1] * x[i - 1]
        drifted /= drifted.sum()
        assert np.allclose(np.sort(run.weights[i]), np.sort(drifted), atol=1e-12)


def test_one_asset_is_just_holding_it():
    x = np.array([[1.1], [0.9], [1.3]])
    assert math.isclose(ram(x, np.zeros((3, 1), dtype=int)).final, 1.1 * 0.9 * 1.3)


def test_single_period_hand_check():
    x = np.array([[1.2, 0.8, 1.0]])
    # equal weights: any ranking gives the mean, 1.0
    assert math.isclose(ram(x, [[2, 0, 1]]).final, 1.0)
    # second period: pots are now 0.4, 0.333, 0.267 (of wealth 1)
    x2 = np.array([[1.2, 0.8, 1.0], [1.0, 2.0, 1.0]])
    w = ram(x2, [[0, 2, 1], [1, 0, 2]]).final
    assert math.isclose(w, 1.2 / 3 * 2.0 + 1.0 / 3 + 0.8 / 3)


@given(markets())
def test_baselines(mk):
    x, _ = mk
    bah = buy_and_hold(x).final
    assert math.isclose(bah, np.prod(x, axis=0).mean(), rel_tol=1e-9)
    assert geometric_mean_benchmark(x) <= bah * (1 + RTOL)            # AM >= GM
    assert bah <= best_asset_in_hindsight(x) * (1 + RTOL)
    assert best_asset_in_hindsight(x) <= best_switching_in_hindsight(x) * (1 + RTOL)
    assert math.isclose(constant_rebalanced(x).final, np.prod(x.mean(axis=1)), rel_tol=1e-9)
    run = buy_and_hold(x)
    assert np.allclose(run.wealth, np.cumprod((run.weights * x).sum(axis=1)), rtol=1e-12)


# ------------------------------------------------------------------ forecaster D_p

def test_noisy_rankings_endpoints():
    rng = np.random.default_rng(0)
    x = np.exp(rng.normal(0, 0.1, size=(50, 4)))
    assert np.array_equal(noisy_rankings(x, 1.0, rng), perfect_rankings(x))
    assert np.array_equal(noisy_rankings(x, 0.0, rng), adversarial_rankings(x))
    r = noisy_rankings(x, 0.5, rng)
    assert all(sorted(row) == [0, 1, 2, 3] for row in r)


def test_noisy_rankings_mix_rate():
    rng = np.random.default_rng(1)
    x = np.exp(rng.normal(0, 0.1, size=(4000, 5)))
    good = perfect_rankings(x)
    hit = (noisy_rankings(x, 0.8, rng) == good).all(axis=1).mean()
    # perfect with prob 0.6, plus a random permutation that happens to be perfect (1/120)
    assert abs(hit - (0.6 + 0.4 / 120)) < 0.03
    with pytest.raises(ValueError):
        noisy_rankings(x, 1.5, rng)


def test_better_forecasts_earn_more_on_average():
    rng = np.random.default_rng(2)
    x = np.exp(rng.normal(0, 0.05, size=(250, 5)))
    mean = {p: np.mean([math.log(ram(x, noisy_rankings(x, p, rng)).final) for _ in range(30)])
            for p in (0.0, 0.5, 1.0)}
    assert mean[0.0] < mean[0.5] < mean[1.0]


# ------------------------------------------------------------------ input checks

@pytest.mark.parametrize("bad", [np.array([[1.0, -1.0]]), np.array([[1.0, np.nan]]), np.ones(3)])
def test_rejects_bad_relatives(bad):
    with pytest.raises(ValueError):
        ram(bad, np.zeros((1, 2), dtype=int))


def test_rejects_non_permutation_ranking():
    with pytest.raises(ValueError):
        ram(np.ones((1, 3)), [[0, 0, 1]])


def test_exhaustive_small_case_over_all_rankings():
    """Brute force every ranking pair on a tiny market: the worst is still >= GM, and the
    perfect ranking is the best (rearrangement inequality)."""
    x = np.array([[1.5, 0.7, 1.0], [0.6, 1.4, 1.1]])
    perms = list(itertools.permutations(range(3)))
    worst = min(ram(x, [a, b]).final for a in perms for b in perms)
    best = max(ram(x, [a, b]).final for a in perms for b in perms)
    assert worst >= geometric_mean_benchmark(x) * (1 - RTOL)
    assert math.isclose(best, ram(x, perfect_rankings(x)).final, rel_tol=1e-12)


# ------------------------------------------------------------------ trust dial (our addition)

@given(markets(), st.floats(0.0, 1.0))
def test_trust_split_is_the_mix_and_keeps_both_floors(mk, lam):
    x, rng = mk
    r = random_rankings(rng, *x.shape)
    run = trust_split(x, r, lam)
    mix = lam * buy_and_hold(x).final + (1 - lam) * ram(x, r).final
    assert math.isclose(run.final, mix, rel_tol=1e-9)
    assert run.final >= trust_split_floor(x, lam) * (1 - RTOL)
    assert trust_split_floor(x, lam) >= geometric_mean_benchmark(x) * (1 - RTOL)
    good = trust_split(x, perfect_rankings(x), lam).final
    assert good >= (1 - lam) * consistency_floor(x) * (1 - RTOL)
    assert np.allclose(run.weights.sum(axis=1), 1) and np.all(run.weights >= 0)
    growth = (run.weights * x).sum(axis=1)
    assert np.allclose(run.wealth, np.cumprod(growth), rtol=1e-9)


def test_trust_split_endpoints():
    rng = np.random.default_rng(3)
    x = np.exp(rng.normal(0, 0.05, size=(60, 4)))
    r = random_rankings(rng, 60, 4)
    assert math.isclose(trust_split(x, r, 0.0).final, ram(x, r).final, rel_tol=1e-12)
    assert math.isclose(trust_split(x, r, 1.0).final, buy_and_hold(x).final, rel_tol=1e-12)
    with pytest.raises(ValueError):
        trust_split(x, r, 1.2)


# ------------------------------------------------------------------ real-data helpers

def test_relatives_from_closes():
    c = np.array([[10.0, 2.0], [11.0, 1.0], [11.0, 4.0]])
    assert np.allclose(relatives_from_closes(c), [[1.1, 0.5], [1.0, 4.0]])


def _future_changed(x, i):
    y = x.copy()
    y[i:] = np.exp(np.random.default_rng(99).normal(0, 0.3, size=y[i:].shape))
    return y


@pytest.mark.parametrize("make", [lambda x: momentum_rankings(x, 5),
                                  lambda x: np.array([ranking_features(x, i) for i in range(len(x))])])
def test_forecasts_use_only_the_past(make):
    rng = np.random.default_rng(4)
    x = np.exp(rng.normal(0, 0.05, size=(80, 4)))
    a, b = make(x), make(_future_changed(x, 50))
    assert np.array_equal(a[:51], b[:51])  # period 50 may use periods < 50 only


def test_gbm_rankings_use_only_the_past():
    pytest.importorskip("sklearn")
    from trustdial.portfolio import gbm_rankings
    rng = np.random.default_rng(5)
    x = np.exp(rng.normal(0, 0.05, size=(200, 4)))
    kw = dict(train_window=100, refit_every=20, min_train=60, max_iter=20)
    a, b = gbm_rankings(x, **kw), gbm_rankings(_future_changed(x, 150), **kw)
    assert np.array_equal(a[:151], b[:151])
    assert all(sorted(row) == [0, 1, 2, 3] for row in a)


def test_gbm_rankings_learn_a_planted_signal():
    """If yesterday's winner tends to win again, the model should find it."""
    pytest.importorskip("sklearn")
    from trustdial.portfolio import gbm_rankings
    rng = np.random.default_rng(6)
    n, m = 400, 4
    x = np.ones((n, m))
    x[0] = np.exp(rng.normal(0, 0.02, m))
    for i in range(1, n):
        x[i] = np.exp(rng.normal(0, 0.02, m) + 0.6 * np.log(x[i - 1]))
    r = gbm_rankings(x, train_window=200, refit_every=50, min_train=100, max_iter=50)
    acc = ranking_accuracy(x[100:], r[100:])
    assert acc["spearman"] > 0.2 and acc["top_hit"] > 1 / m


def test_ranking_accuracy_endpoints():
    rng = np.random.default_rng(7)
    x = np.exp(rng.normal(0, 0.05, size=(50, 5)))
    good, bad = ranking_accuracy(x, perfect_rankings(x)), ranking_accuracy(x, adversarial_rankings(x))
    assert good["top_hit"] == 1.0 and math.isclose(good["spearman"], 1.0)
    assert bad["top_hit"] == 0.0 and math.isclose(bad["spearman"], -1.0)


def test_paper_lemma_a1_zero_growth_error_is_above_one_half():
    """RAM paper, Lemma A.1 (two assets, bet lam on the forecast winner, rest 50/50).

    Parts 1, 2 and 4 hold as printed. Part 3 says the zero-growth error rate
    eps*(lam) lies in (0, 1/2) for lam >= 1/3; in fact, with the paper's own
    formula, it lies in [1/2, 1): growth at eps = 1/2 is log(5/4) + log(1 - (3 lam/5)^2)/2,
    which is >= 0 for every lam in [0, 1]. So a forecast that is right more often
    than not never loses money in expectation of log-growth here.
    """
    def growth(lam, eps):
        return math.log(1.25) + (1 - eps) * math.log(1 + 0.6 * lam) + eps * math.log(1 - 0.6 * lam)

    def eps_star(lam):   # the paper's closed form
        return (math.log(1.25) + math.log(1 + 0.6 * lam)) / (math.log(1 + 0.6 * lam) - math.log(1 - 0.6 * lam))

    for lam in np.linspace(1 / 3 + 1e-6, 1.0, 50):
        e = eps_star(lam)
        assert growth(lam, e) == pytest.approx(0.0, abs=1e-12)
        assert 0.5 - 1e-12 <= e < 1.0
        assert growth(lam, 0.5) >= -1e-12
    # Part 1 (expected wealth) by exact enumeration over the number of wrong forecasts.
    lam, eps, n = 0.5, 0.3, 12
    exact = sum(math.comb(n, k) * eps**k * (1 - eps)**(n - k)
                * (1.25 - 0.75 * lam)**k * (1.25 + 0.75 * lam)**(n - k) for k in range(n + 1))
    assert exact == pytest.approx(1.25**n * (1 + 0.6 * lam * (1 - 2 * eps))**n, rel=1e-12)
