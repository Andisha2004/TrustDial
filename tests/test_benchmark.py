import math

import numpy as np
import pytest

from trustdial import AdaPO, gbm_path, rolling_windows, run
from trustdial.benchmark import (
    AdaPOAtLambda, ProfileAtLambda, Row, default_rules, robustness_for, run_benchmark, summarize,
)
from trustdial.bounds import sun_one_way_tradeoff
from trustdial.predictors import LastWindowMax

W = 60


@pytest.fixture(scope="module")
def setup():
    s = gbm_path(W * 25, 100.0, 0.01, np.random.default_rng(0))
    insts = list(rolling_windows(s, W))  # oracle bounds: every week respects [L, U]
    lwm = [LastWindowMax().predict(s, i.start, W) if i.start >= W else None for i in insts]
    exact = [i.opt for i in insts]
    return insts, {"last-max": lwm, "exact": exact}


def test_matched_robustness_wrappers():
    theta = 20.0
    for lam in (0.0, 0.3, 1.0):
        assert robustness_for(theta, lam) == pytest.approx(sun_one_way_tradeoff(theta, lam)[1])
    s = gbm_path(W, 100.0, 0.02, np.random.default_rng(1))
    inst = next(iter(rolling_windows(s, W)))
    P = inst.opt * 0.97
    a = run(AdaPOAtLambda(0.4), inst, P).sold
    b = run(AdaPO(robustness_for(inst.theta, 0.4)), inst, P).sold
    np.testing.assert_array_equal(a, b)
    assert run(ProfileAtLambda(0.4), inst, P).ratio <= robustness_for(inst.theta, 0.4) * (1 + 1e-9)


def test_benchmark_respects_proven_bounds_and_is_deterministic(setup):
    insts, fc = setup
    rules = default_rules(lams=(0.5,))
    rows = run_benchmark("SYN", insts, fc, rules, crash_probs=(0.0, 0.5), seed=1)
    rows2 = run_benchmark("SYN", insts, fc, rules, crash_probs=(0.0, 0.5), seed=1)
    assert [r.ratio for r in rows] == [r.ratio for r in rows2]
    summ = summarize(rows)
    assert all(s["bound_violations"] == 0 for s in summ)
    assert all(s["in_range_weeks"] == s["n"] for s in summ)
    # first week has no last-max forecast, so it is dropped for every rule
    assert {r.week for r in rows} == set(range(1, len(insts)))
    # every rule saw the same crashed weeks: TWAP and the threshold rule share each week's max
    opt = lambda name: {(r.crash_prob, r.week): r.opt for r in rows if r.rule == name}
    assert opt("twap") == opt("one-way-threshold")


def test_exact_forecast_beats_or_matches_no_forecast_for_sun(setup):
    insts, fc = setup
    rows = run_benchmark("SYN", insts, fc, default_rules(lams=(0.25,)), crash_probs=(0.0,))
    get = lambda rule, f: np.mean([r.ratio for r in rows if r.rule == rule and r.forecaster == f])
    assert get("follow-forecast", "exact") == pytest.approx(1.0)
    assert get("sun-one-way(lam=0.25)", "exact") <= get("one-way-threshold", "-")


def test_crash_depth_option(setup):
    insts, fc = setup
    rows = run_benchmark("SYN", insts[:5], {"exact": [i.opt for i in insts[:5]]}, default_rules(lams=()),
                         crash_probs=(1.0,), crash_to=0.8)
    for r in rows:
        assert r.ratio >= 1.0 and not math.isnan(r.ratio)


def test_mean_share_averages_the_weekly_shares():
    def row(week, ratio):
        return Row("X", "-", 0.0, "r", "one-way", week, 4.0, True, ratio, 1.0, ratio, math.nan, math.nan)
    s = summarize([row(0, 1.0), row(1, 2.0)])[0]  # shares 100% and 50%
    assert s["mean"] == pytest.approx(1.5) and s["mean_share"] == pytest.approx(0.75)
