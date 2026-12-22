"""Tests for Zhang, Zhao & Zomaya (NeurIPS 2026): MOP_GM and POP_GM.

Each test names the result of the paper it checks.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from trustdial.portfolio import (
    buy_and_hold, constant_rebalanced, geometric_mean_benchmark, perfect_rankings, ram,
    rankings_from_forecasts, trust_split, best_switching_in_hindsight,
)
from trustdial.portfolio_frontier import (
    consistency_lower_bound, cost_factor, drifted, gm_path, in_safe_set, in_safe_set_with_costs,
    mop_gm, pop_gm, safe_argmax, with_costs,
)

RTOL = 1e-9


@st.composite
def markets(draw, max_n=30, max_m=6, min_m=2):
    n = draw(st.integers(1, max_n))
    m = draw(st.integers(min_m, max_m))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    spread = draw(st.sampled_from([0.01, 0.1, 0.5, 1.2]))
    x = np.exp(np.clip(rng.normal(0, spread, size=(n, m)), -1.5, 1.5))
    return x, rng


def random_safe_point(rng, sigma, m):
    """A random point of B(sigma): mix a random portfolio towards equal weights.
    (Near sigma = 1, a float-level test of sum(log b) cannot see deviations below
    ~1e-8, so we return equal weights exactly there.)"""
    u = np.full(m, 1.0 / m)
    if sigma >= 1 - 1e-12:
        return u
    b = rng.dirichlet(np.ones(m) * 0.5)
    lo, hi = 0.0, 1.0                      # largest t with u + t (b - u) safe
    for _ in range(60):
        mid = (lo + hi) / 2
        if in_safe_set(u + mid * (b - u), sigma, tol=0):
            lo = mid
        else:
            hi = mid
    return u + rng.uniform(0, 1) * lo * (b - u)


# ------------------------------------------------------------- Lemma 3.1 / A.2

@given(st.integers(2, 6), st.floats(0.05, 1.0), st.integers(0, 10_000))
def test_safe_set_is_exactly_the_one_step_gm_floor(m, sigma, seed):
    """b in B(sigma)  <=>  b.x >= sigma * GM(x) for every x."""
    rng = np.random.default_rng(seed)
    b = random_safe_point(rng, sigma, m)
    for _ in range(50):
        x = np.exp(rng.normal(0, 1.0, m))
        assert b @ x >= sigma * np.exp(np.log(x).mean()) * (1 - RTOL)
    # just outside: x = 1/b breaks the floor (the necessity proof's choice)
    out = safe_argmax(np.arange(m, dtype=float), sigma * 0.999)
    if not in_safe_set(out, sigma):
        x = 1 / out
        assert out @ x < sigma * np.exp(np.log(x).mean())


def test_sigma_one_forces_equal_weights():
    """Corollary 3.2 / A.3."""
    for m in (2, 3, 7):
        assert np.allclose(safe_argmax(np.arange(m, dtype=float), 1.0), 1 / m)
        assert not in_safe_set(np.r_[0.5 + 1e-6, np.full(m - 1, (0.5 - 1e-6) / (m - 1))], 1.0)


# ------------------------------------------------------------- Lemma A.5, A.6

@given(st.integers(2, 6), st.floats(0.05, 0.999), st.integers(0, 10_000))
def test_safe_argmax_is_optimal_and_matches_closed_form(m, sigma, seed):
    rng = np.random.default_rng(seed)
    y = np.exp(rng.normal(0, 0.3, m))
    b = safe_argmax(y, sigma)
    assert in_safe_set(b, sigma)
    # product constraint active (generic case)
    assert math.isclose(np.log(b).sum(), m * math.log(sigma / m), rel_tol=1e-9, abs_tol=1e-9)
    # KKT form b_j = lam / (mu - y_j): recover mu, lam and check the value formula
    inv = 1 / b
    slope, icpt = np.polyfit(y, inv, 1)             # inv = (mu - y)/lam
    lam = -1 / slope
    mu = icpt * lam
    assert mu > y.max()
    value = mu - sigma * np.exp(np.log(mu - y).mean())
    assert math.isclose(b @ y, value, rel_tol=1e-7)
    # no random safe point does better
    for _ in range(200):
        assert random_safe_point(rng, sigma, m) @ y <= b @ y * (1 + 1e-12)


@given(st.integers(2, 6), st.floats(0.05, 0.999), st.floats(0.01, 100), st.floats(-5, 5), st.integers(0, 999))
def test_scale_and_shift_do_not_change_the_choice(m, sigma, alpha, beta, seed):
    """Lemma A.6: y and alpha*y + beta give the same portfolio."""
    y = np.exp(np.random.default_rng(seed).normal(0, 0.3, m))
    assert np.allclose(safe_argmax(y, sigma), safe_argmax(alpha * y + beta, sigma), atol=1e-9)


def test_all_equal_predictions_give_equal_weights():
    assert np.allclose(safe_argmax(np.full(4, 1.3), 0.5), 0.25)


# ------------------------------------------------------------- Theorem 3.4 / A.7

@given(markets())
def test_mop_robust_for_any_prediction(mk):
    x, rng = mk
    gm = gm_path(x)
    for y in (rng.uniform(0.01, 10, x.shape), 1 / x, -x, np.ones_like(x)):
        run = mop_gm(x, y)
        assert np.all(run.wealth >= gm * (1 - RTOL))        # every prefix, not only the end
        assert np.all([in_safe_set(b, s, tol=1e-9) for b, s in zip(run.weights, run.sigma)])


@given(markets())
def test_mop_consistency_bound(mk):
    x, _ = mk
    w = mop_gm(x, x).final
    lb = consistency_lower_bound(x)
    assert w >= lb * (1 - RTOL)
    assert lb >= best_switching_in_hindsight(x) / x.shape[1] * (1 - RTOL)
    assert lb >= geometric_mean_benchmark(x) * (1 - RTOL)


@given(markets(), st.floats(0.01, 100), st.floats(-3, 3))
def test_consistent_predictions_are_any_affine_copy(mk, alpha, beta):
    """'Perfect' means y = alpha x + beta per period, not y = x."""
    x, _ = mk
    assert math.isclose(mop_gm(x, alpha * x + beta).final, mop_gm(x, x).final, rel_tol=1e-7)


@given(markets(), st.floats(0.0, 1.0))
def test_mop_is_maximal_among_gm_robust_rules(mk, lam):
    """Remark 3.5: with perfect predictions MOP beats every GM-robust rule we have."""
    x, rng = mk
    best = mop_gm(x, x).final * (1 + 1e-9)
    assert ram(x, perfect_rankings(x)).final <= best
    assert buy_and_hold(x).final <= best
    assert constant_rebalanced(x).final <= best
    assert trust_split(x, perfect_rankings(x), lam).final <= best
    # and random GM-robust policies (each step a random point of their own B(sigma))
    for _ in range(5):
        s = g = 1.0
        for xi in x:
            b = random_safe_point(rng, min(1.0, g / s), x.shape[1])
            s *= b @ xi
            g *= np.exp(np.log(xi).mean())
        assert s >= g * (1 - RTOL) and s <= best


@given(markets(max_m=2))
def test_with_two_assets_mop_is_ram(mk):
    """Our observation (matches the paper's Tables 4-5, where they tie for m = 2):
    RAM's weights always sit on the edge of B(sigma) when m = 2, so the two agree."""
    x, rng = mk
    y = rng.uniform(0.5, 2, x.shape)
    assert math.isclose(mop_gm(x, y).final, ram(x, rankings_from_forecasts(y)).final, rel_tol=1e-7)


@given(markets())
def test_smoothness_identity(mk):
    """Theorem A.7.3: wealth = (consistency envelope along the run's residuals) * prod eta_i,
    with eta_i = b_i.x_i / max_{B(sigma_i)} b.x_i in (0, 1]."""
    x, rng = mk
    run = mop_gm(x, rng.uniform(0.5, 2, x.shape))
    eta = np.array([(b @ xi) / (safe_argmax(xi, s) @ xi) for b, xi, s in zip(run.weights, x, run.sigma)])
    assert np.all(eta <= 1 + 1e-12) and np.all(eta > 0)


@given(st.integers(2, 6), st.floats(0.05, 0.999), st.floats(0.1, 5), st.floats(-2, 2),
       st.floats(0, 0.5), st.integers(0, 9999))
def test_local_smoothness_bound(m, sigma, alpha, beta, eps, seed):
    """Lemma 3.6 / A.8: ||y - (alpha x + beta)||_inf <= eps  =>  b_y.x >= b_x.x - 2 eps / alpha."""
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(0, 0.3, m))
    y = alpha * x + beta + rng.uniform(-eps, eps, m)
    bx, by = safe_argmax(x, sigma), safe_argmax(y, sigma)
    assert by @ x >= bx @ x - 2 * eps / alpha - 1e-9


# ------------------------------------------------------------- with costs

def test_cost_factor_and_turnover():
    """Lemma 4.1 / A.9 and the cost model of Section 4."""
    a, b = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
    assert math.isclose(cost_factor(a, b, 0.001, 0.001), 1 - 0.001 * 0.6)
    assert cost_factor(a, a, 0.2, 0.3) == 1.0


@settings(max_examples=60, deadline=None)
@given(markets(max_n=15, max_m=4), st.sampled_from([0.001, 0.003, 0.01, 0.1]))
def test_pop_robust_after_costs_for_any_prediction(mk, k):
    """Lemma A.13: POP's wealth after costs never falls below GM, on every prefix."""
    x, rng = mk
    gm = gm_path(x)
    for y in (rng.uniform(0.01, 10, x.shape), x, 1 / x):
        run = pop_gm(x, y, k, k)
        assert np.all(run.wealth >= gm * (1 - RTOL))
        a = np.full(x.shape[1], 1 / x.shape[1])
        for i, (b, s) in enumerate(zip(run.weights, run.sigma)):
            if i:
                assert in_safe_set_with_costs(b, s, a, k, k, tol=1e-9)
            a = drifted(b, x[i])


@settings(max_examples=30, deadline=None)
@given(markets(max_n=12, max_m=4))
def test_pop_without_costs_is_mop(mk):
    x, rng = mk
    y = rng.uniform(0.5, 2, x.shape)
    assert math.isclose(pop_gm(x, y, 0, 0).final, mop_gm(x, y).final, rel_tol=1e-9)


def test_paper_worked_example_greedy_is_not_maximal():
    """Section 4's example: m = 2, k_s = k_b = 0.2, returns (1/2,1), (3/2,1), (1/2,1),
    perfect predictions. The paper reports S_2 = 0.87604 for POP vs 0.875 for uniform
    buy-and-hold, then S_3 = 0.65411 for POP vs 0.6875 for buy-and-hold.
    We get the same S_2, and S_3 = 0.65433 (a brute-force grid confirms 0.65433 is the
    greedy optimum; the paper's 0.65411 is slightly below it). Either way buy-and-hold
    wins at n = 3: greedy is not best on every path (Theorem 4.2)."""
    x = np.array([[0.5, 1.0], [1.5, 1.0], [0.5, 1.0]])
    pop = pop_gm(x, x, 0.2, 0.2)
    bah = buy_and_hold(x)
    assert math.isclose(pop.wealth[0], 0.75) and math.isclose(bah.wealth[0], 0.75)
    assert math.isclose(pop.wealth[1], 0.876041667, rel_tol=1e-6)
    assert math.isclose(bah.wealth[1], 0.875) and math.isclose(bah.wealth[2], 0.6875)
    assert math.isclose(pop.wealth[2], 0.654334, rel_tol=1e-5)
    assert np.allclose(pop.weights[2], [0.489, 0.511], atol=1e-3)
    assert np.allclose(bah.weights[2], [0.428571, 0.571429], atol=1e-6)
    # brute force over every safe period-3 action from POP's state
    a3, s3 = drifted(pop.weights[1], x[1]), gm_path(x)[1] / pop.wealth[1]
    grid = [np.array([t, 1 - t]) for t in np.linspace(0.3, 0.7, 20001)]
    best = max(cost_factor(a3, b, 0.2, 0.2) * b @ x[2] for b in grid
               if in_safe_set_with_costs(b, s3, a3, 0.2, 0.2, tol=0))
    assert pop.wealth[2] >= pop.wealth[1] * best * (1 - 1e-6)


def test_split_trade_beats_direct_trade():
    """Lemma A.15: with costs, moving halfway twice can reach more exposure than one
    move. Build q as in the proof and check all three claims."""
    from trustdial.portfolio_frontier import _pop_step

    m, k = 3, 0.1                                  # kappa = k_s + k_b = 0.1
    a = 0.05                                       # 1/a - (m-1)/(1-a) - m kappa > 0
    assert 1 / a - (m - 1) / (1 - a) - m * k > 0
    q = np.r_[a, np.full(m - 1, (1 - a) / (m - 1))]
    sigma = m * np.exp(np.log(q).mean())
    e1 = np.r_[1.0, np.zeros(m - 1)]
    b_star = _pop_step(e1, sigma, q, k)            # argmax Phi(q,b) b_1 over D(q)
    assert b_star[0] > a
    p_star = (q + b_star) / 2
    assert in_safe_set_with_costs(p_star, sigma, q, k, 0, tol=1e-12)                    # claim 1
    sigma2 = sigma / cost_factor(q, p_star, k, 0)
    assert in_safe_set_with_costs(b_star, sigma2, p_star, k, 0, tol=1e-12)              # claim 2
    split = cost_factor(q, p_star, k, 0) * cost_factor(p_star, b_star, k, 0) * b_star[0]
    direct = cost_factor(q, b_star, k, 0) * b_star[0]
    d = k / 2 * np.abs(q - b_star).sum()
    assert split > direct and math.isclose(split - direct, d * d / 4 * b_star[0], rel_tol=1e-9)  # claim 3


def test_no_rule_is_best_on_every_path_with_costs():
    """Theorem 4.2's construction: two paths that agree for two periods. Not trading
    is needed to match buy-and-hold on one; the split trade beats it on the other."""
    from trustdial.portfolio_frontier import _pop_step

    m, k = 3, 0.1
    a = 0.05
    q = np.r_[a, np.full(m - 1, (1 - a) / (m - 1))]
    sigma = m * np.exp(np.log(q).mean())
    b_star = _pop_step(np.r_[1.0, np.zeros(m - 1)], sigma, q, k)
    p_star = (q + b_star) / 2
    direct = cost_factor(q, b_star, k, 0) * b_star[0]
    delta = (cost_factor(q, p_star, k, 0) * cost_factor(p_star, b_star, k, 0) - cost_factor(q, b_star, k, 0)) * b_star[0]
    M = 2 * max(1, 1 / delta)
    x_minus = np.array([m * q, np.ones(m), np.r_[1.0, np.full(m - 1, M)]])
    x_plus = np.array([m * q, np.ones(m), np.r_[M, np.ones(m - 1)]])
    no_trade = buy_and_hold(x_minus).final
    assert math.isclose(no_trade, a + M * (1 - a))
    # split-trade policy P on x_plus
    split_plus = cost_factor(q, p_star, k, 0) * cost_factor(p_star, b_star, k, 0) * (M * b_star[0] + 1 - b_star[0])
    # any rule that does not trade at period 2 earns at most M * direct + 1 on x_plus
    assert split_plus > M * direct + 1
    # POP itself, with exact predictions, loses to one of the two on one of the paths
    pop_m, pop_p = pop_gm(x_minus, x_minus, k, 0).final, pop_gm(x_plus, x_plus, k, 0).final
    assert pop_m < no_trade - 1e-9 or pop_p < split_plus - 1e-9
    assert pop_m >= geometric_mean_benchmark(x_minus) * (1 - RTOL)
    assert pop_p >= geometric_mean_benchmark(x_plus) * (1 - RTOL)


@given(markets(max_n=20))
def test_with_costs_ex_post(mk):
    x, rng = mk
    run = mop_gm(x, rng.uniform(0.5, 2, x.shape))
    assert np.allclose(with_costs(run, x, 0, 0), run.wealth, rtol=1e-12)
    bah = buy_and_hold(x)
    assert np.allclose(with_costs(bah, x, 0.01, 0.01), bah.wealth, rtol=1e-9)  # never trades
    w = with_costs(run, x, 0.002, 0.001)
    assert np.all(w <= run.wealth * (1 + 1e-12))


def test_input_checks():
    with pytest.raises(ValueError):
        mop_gm(np.ones((2, 3)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        pop_gm(np.ones((2, 3)), np.ones((2, 3)), 0.3, 0.3)


def _random_pop_state(rng, m):
    """A weight vector a, a sigma at or inside a's edge, a forecast and a fee."""
    a = rng.dirichlet(np.ones(m) * rng.choice([0.5, 1.0, 5.0]))
    sigma = float(m * np.exp(np.log(a).mean()) * rng.choice([1.0, 0.999, 0.9, 0.5]))
    y = np.exp(rng.normal(0, rng.choice([0.01, 0.05, 0.3]), m))
    return a, sigma, y, float(rng.choice([0.002, 0.02, 0.2]))


def test_pop_step_is_the_best_safe_trade_grid():
    """The interior-point step against a brute-force search over a fine grid of the
    3-asset simplex: no safe grid point does better."""
    from trustdial.portfolio_frontier import _pop_step

    rng = np.random.default_rng(11)
    t = np.linspace(1e-6, 1 - 1e-6, 601)
    u, v = np.meshgrid(t, t)
    keep = u + v < 1
    grid = np.stack([u[keep], v[keep], 1 - u[keep] - v[keep]], axis=1)
    for _ in range(25):
        a, sigma, y, kappa = _random_pop_state(rng, 3)
        b = _pop_step(y, sigma, a, kappa)
        assert in_safe_set_with_costs(b, sigma, a, kappa, 0, tol=1e-12)
        ours = cost_factor(a, b, kappa, 0) * b @ y
        phi = 1 - kappa / 2 * np.abs(grid - a).sum(axis=1)
        safe = (phi >= sigma) & (3 * np.log(np.maximum(phi, 1e-300)) + np.log(grid).sum(axis=1) >= 3 * math.log(sigma / 3))
        best = float((phi * (grid @ y))[safe].max()) if safe.any() else 0.0
        assert ours >= best * (1 - 1e-9)


def test_pop_step_matches_an_independent_conic_solver():
    """Cross-check against cvxpy (Clarabel), when it is installed; not a dependency."""
    cp = pytest.importorskip("cvxpy")
    from trustdial.portfolio_frontier import _pop_step

    rng = np.random.default_rng(5)
    for _ in range(40):
        m = int(rng.integers(2, 9))
        a, sigma, y, kappa = _random_pop_state(rng, m)
        b = _pop_step(y, sigma, a, kappa)
        bb, d = cp.Variable(m), cp.Variable(m)
        phi = 1 - kappa / 2 * cp.sum(d)
        cons = [cp.sum(bb) == 1, bb >= 0, d >= a - bb, d >= bb - a,
                m * cp.log(phi) + cp.sum(cp.log(bb)) >= m * math.log(sigma / m)]
        cp.Problem(cp.Maximize(cp.log(phi) + cp.log((y / y.max()) @ bb)), cons).solve()
        ref = cost_factor(a, np.asarray(bb.value), kappa, 0) * np.asarray(bb.value) @ y
        assert cost_factor(a, b, kappa, 0) * b @ y >= ref * (1 - 1e-6)
