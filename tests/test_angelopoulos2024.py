"""Adversarial verification of PROFILE and ADA-PO (Elenter et al., NeurIPS 2024)."""

import math

import numpy as np
import pytest

from trustdial.bounds import sun_one_way_tradeoff
from hypothesis import assume, given, strategies as st

from trustdial import Instance, OneWayThreshold, SunOneWay, one_way_trading_ratio, rise_then_crash, run
from trustdial.angelopoulos2024 import (
    AdaPO, Profile, ProfileAlgorithm, is_feasible, profile_threshold, smallest_feasible, tolerance_profile,
)
from trustdial.bounds import one_way_consistency_lower_bound

from conftest import RTOL, any_instance


def lam_for_robustness(theta, r):
    """Sun et al.'s lambda whose robustness gamma(lambda) equals r."""
    a = one_way_trading_ratio(theta)
    return 1.0 - (r - a) / (theta - a)


@st.composite
def feasible_profiles(draw):
    """A random unimodal profile over [L, U], scaled up just enough to be feasible."""
    L = draw(st.floats(0.5, 1e4))
    theta = draw(st.floats(1.05, 200.0))
    U = L * theta
    k = draw(st.integers(1, 6))
    cuts = sorted(set(draw(st.lists(st.floats(0.01, 0.99), min_size=k - 1, max_size=k - 1))))
    qs = [L]
    for q in [L * theta**c for c in cuts] + [U]:
        if q > qs[-1] * (1 + 1e-9):
            qs.append(q)
    qs[-1] = U
    qs = tuple(qs)
    n = len(qs) - 1
    valley = draw(st.integers(0, n - 1))
    base = draw(st.floats(1.0, 3.0))
    steps = draw(st.lists(st.floats(0.0, 2.0), min_size=n, max_size=n))
    ts = [base + sum(steps[min(i, valley) + 1 : max(i, valley) + 1]) for i in range(n)]
    prof = Profile(qs, tuple(ts))
    a = smallest_feasible(lambda x: prof.scaled(x), 1e-6, theta * 2)  # minimal feasible extension G_a
    return prof.scaled(a * (1 + draw(st.floats(0.0, 0.5))))


# ----------------------------------------------------------- PROFILE

@pytest.mark.parametrize("theta", [1.5, 2.0, 10.0, 100.0, 1e4])
def test_constant_profile_is_feasible_exactly_from_alpha_star(theta):
    """A flat profile t everywhere is plain competitiveness: feasible iff t >= alpha* (El-Yaniv)."""
    a = one_way_trading_ratio(theta)
    flat = lambda t: Profile((1.0, theta), (t,))
    assert not is_feasible(flat(a * (1 - 1e-6)))
    assert is_feasible(flat(a * (1 + 1e-9)))
    assert smallest_feasible(flat, 1.0, theta) == pytest.approx(a, rel=1e-8)


@given(L=st.floats(0.5, 1e4), theta=st.floats(1.01, 500.0))
def test_flat_alpha_star_profile_recovers_classic_threshold(L, theta):
    a = one_way_trading_ratio(theta)
    res = profile_threshold(Profile((L, L * theta), (a * (1 + 1e-12),)))
    ref = OneWayThreshold()
    ref.reset(L, L * theta, 1)
    for w in np.linspace(0, 0.999, 50):
        assert res.threshold(w) == pytest.approx(ref.phi(w), rel=1e-6)


@given(prof=feasible_profiles(), data=st.data())
def test_profile_algorithm_respects_its_profile(prof, data):
    """Theorem 4.1 / Corollary 4.1: on every path, ratio <= profile value at the true peak."""
    L, U = prof.L, prof.U
    alg = ProfileAlgorithm(prof)
    peak = L * (U / L) ** data.draw(st.floats(0.0, 1.0))
    # worst-case shape (Remark 2.1) plus arbitrary paths below the peak
    inst = rise_then_crash(L, U, peak, n_rise=data.draw(st.integers(1, 300)))
    assert run(alg, inst).ratio <= prof.ratio_for(inst.opt) * (1 + RTOL)
    us = data.draw(st.lists(st.floats(0, 1), min_size=1, max_size=40))
    p = np.clip(L * (U / L) ** np.asarray(us), L, U)
    rand = Instance(p, L, U)
    assert run(alg, rand).ratio <= prof.ratio_for(rand.opt) * (1 + RTOL)


@given(prof=feasible_profiles())
def test_profile_decision_is_tight(prof):
    """Infeasibility is real: shrinking the minimal feasible extension by 0.1% makes it infeasible."""
    a = smallest_feasible(lambda x: prof.scaled(x), 1e-6, 1.0)
    assume(min(prof.scaled(a).ratios) > 1.0 + 1e-6)
    assert is_feasible(prof.scaled(a))
    assert not is_feasible(prof.scaled(a * 0.999))


def test_profile_threshold_is_well_formed():
    prof = tolerance_profile(1.0, 100.0, 67.8, 4.0)
    phi = profile_threshold(prof).threshold
    vals = [phi(w) for w in np.linspace(0, 1, 501)]
    assert np.all(np.diff(vals) >= -1e-9) and vals[0] >= 1.0 and phi(1.0) == pytest.approx(100.0)


def test_paper_profile_example():
    """Section 6 set-up: M = 100, r = 4, intervals at 0.9 and 1.1 of the forecast."""
    prof = tolerance_profile(1.0, 100.0, 67.8, 4.0)
    q = prof.breakpoints
    assert q == pytest.approx((1.0, 0.9 * 67.8, 1.1 * 67.8, 100.0))
    t2 = prof.ratios[1]
    assert 1.0 < t2 < 4.0 and is_feasible(prof)
    assert not is_feasible(tolerance_profile(1.0, 100.0, 67.8, 4.0, inner=t2 * 0.999))


@pytest.mark.parametrize("P", [5.0, 30.0, 67.8, 95.0])
def test_profile_is_smooth_around_the_forecast(P):
    """Within +-10% of the forecast, PROFILE keeps its promised t2 on every worst-case path;
    the robustness r = 4 holds everywhere else."""
    L, U, r = 1.0, 100.0, 4.0
    prof = tolerance_profile(L, U, P, r)
    alg = ProfileAlgorithm(prof)
    for peak in np.geomspace(L, U, 120):
        ratio = run(alg, rise_then_crash(L, U, peak, n_rise=1500), P).ratio
        assert ratio <= prof.ratio_for(peak) * (1 + RTOL)
        assert ratio <= r * (1 + RTOL)


def test_profile_fixes_the_brittle_case_of_sun_et_al():
    """Forecast P = U, true peak 0.01% lower: Sun et al. at robustness r collapses to ~r;
    PROFILE with the same robustness keeps its smooth guarantee t2 < r."""
    L, U, r = 1.0, 10.0, 6.0
    lam = lam_for_robustness(U / L, r)
    inst = rise_then_crash(L, U, U * (1 - 1e-4), n_rise=3000)
    sun = run(SunOneWay(lam), inst, prediction=U).ratio
    prof = tolerance_profile(L, U, U, r, tolerance=0.05)
    prof_ratio = run(ProfileAlgorithm(prof), inst, prediction=U).ratio
    assert sun >= 0.99 * r
    assert prof_ratio <= prof.ratios[-1] * (1 + RTOL) and prof.ratios[-1] < 0.8 * r


def test_profile_validation():
    with pytest.raises(ValueError):
        Profile((1.0, 2.0), (1.5, 1.2))  # length mismatch
    with pytest.raises(ValueError):
        Profile((1.0, 3.0, 2.0), (2.0, 2.0))  # not increasing
    with pytest.raises(ValueError):
        Profile((1.0, 2.0, 3.0, 4.0), (2.0, 3.0, 2.0)).validate()  # not unimodal
    Profile((1.0, 2.0, 3.0, 4.0), (3.0, 2.0, 3.0)).validate(prediction=2.5)
    with pytest.raises(ValueError):
        Profile((1.0, 2.0, 3.0, 4.0), (3.0, 2.0, 3.0)).validate(prediction=3.5)
    with pytest.raises(ValueError):
        run(ProfileAlgorithm(Profile((1.0, 10.0), (1.5,))), Instance(np.array([2.0]), 1.0, 10.0))


# ----------------------------------------------------------- ADA-PO

@st.composite
def robustness_and_case(draw):
    inst = draw(any_instance())
    a = one_way_trading_ratio(inst.theta)
    r = a + draw(st.floats(0.0, 1.0)) * (inst.theta - a)
    P = inst.L * inst.theta ** draw(st.floats(0.0, 1.0))
    return inst, r, P


@given(case=robustness_and_case())
def test_ada_po_is_r_robust(case):
    inst, r, P = case
    assert run(AdaPO(r), inst, prediction=P).ratio <= r * (1 + RTOL)


@given(case=robustness_and_case(), data=st.data())
def test_ada_po_is_pareto_consistent(case, data):
    """Theorem 5.1: with an exact forecast the ratio is <= c(r), the Pareto-optimal consistency."""
    inst, r, P = case
    p = np.minimum(inst.prices, P)
    p[data.draw(st.integers(0, len(p) - 1))] = P
    exact = Instance(p, inst.L, inst.U)
    c = one_way_consistency_lower_bound(inst.theta, r)
    assert run(AdaPO(r), exact, prediction=P).ratio <= c * (1 + RTOL)


@pytest.mark.parametrize("theta", [2.0, 10.0, 100.0])
@pytest.mark.parametrize("frac", [0.0, 0.5, 1.0])
def test_ada_po_bounds_are_tight(theta, frac):
    a = one_way_trading_ratio(theta)
    r = a + frac * (theta - a)
    c = one_way_consistency_lower_bound(theta, r)
    rob = con = 0.0
    for P in np.geomspace(1.0, theta, 11):
        for peak in np.geomspace(1.0, theta, 25):
            rob = max(rob, run(AdaPO(r), rise_then_crash(1.0, theta, peak, n_rise=800), P).ratio)
        con = max(con, run(AdaPO(r), rise_then_crash(1.0, theta, P, n_rise=800), P).ratio)
    assert rob <= r * (1 + RTOL) and con <= c * (1 + RTOL)
    assert rob >= 0.98 * r and con >= 0.98 * c


@given(case=robustness_and_case())
def test_ada_po_dominates_sun_et_al_at_the_first_price_above_forecast(case):
    """Theorem 5.1 (dominance): at the first price >= P, ADA-PO has earned at least as much
    as the Pareto-optimal rule of Sun et al. with the same robustness."""
    inst, r, P = case
    # Below theta - 1 ~ 1e-5 both rules' sold fractions are fixed only to ~1e-7 (their equations
    # cancel down to theta - 1), although revenues still agree to ~1e-12: see the test below.
    assume(inst.theta >= 1.001)
    assume(inst.opt >= P * (1 + 1e-9))
    k = int(np.argmax(inst.prices >= P))
    ada = run(AdaPO(r), inst, prediction=P)
    sun = run(SunOneWay(lam_for_robustness(inst.theta, r)), inst, prediction=P)
    earned = lambda ex: float(np.dot(ex.sold[: k + 1], inst.prices[: k + 1]))
    assume(k < len(inst.prices) - 1)  # exclude the forced final sale
    assert earned(ada) >= earned(sun) * (1 - 1e-9) - 1e-12 * inst.U


@pytest.mark.parametrize("lam", [0.0, 0.001, 0.3, 1.0])
def test_nearly_flat_range_keeps_revenues_together(lam):
    """theta = 1 + 1e-6 (found by Hypothesis): no crash, both r-robust, and dominance at the
    first price >= P holds to the ~1e-6 precision that such a narrow range allows."""
    inst = Instance(np.array([1.0, 1.000001]), 1.0, 1.000001)
    r = sun_one_way_tradeoff(inst.theta, lam)[1]
    ada = run(AdaPO(r), inst, prediction=1.0)
    sun = run(SunOneWay(lam), inst, prediction=1.0)
    assert max(ada.ratio, sun.ratio) <= r * (1 + 1e-12)
    assert ada.sold[0] * inst.prices[0] >= sun.sold[0] * inst.prices[0] - 1e-6


def test_ada_po_beats_sun_et_al_when_the_market_beats_the_forecast():
    """Real paths jump instead of rising continuously; ADA-PO turns that into profit."""
    L, U, r = 1.0, 100.0, 4.0
    lam = lam_for_robustness(U / L, r)
    P = 50.0
    inst = Instance(np.array([10.0, 30.0, 55.0, 70.0, 90.0, 20.0]), L, U)
    ada = run(AdaPO(r), inst, prediction=P).ratio
    sun = run(SunOneWay(lam), inst, prediction=P).ratio
    assert ada < sun and ada <= r


def test_ada_po_input_checks():
    inst = Instance(np.array([2.0, 3.0]), 1.0, 10.0)
    with pytest.raises(ValueError):
        run(AdaPO(1.5), inst, prediction=3.0)  # r below alpha*(10) ~ 2.10
    with pytest.raises(ValueError):
        run(AdaPO(3.0), inst)  # needs a prediction
