"""The website's portfolio section: the saved results it shows, the claims it makes in words, and the
portfolio playground's Python side (site/py/portfolio_playground.py)."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path.insert(0, str(SITE / "py"))
import portfolio_playground as pp  # noqa: E402

sys.path.remove(str(SITE / "py"))
YEARS = ["2021", "2022", "2023", "2024", "2025"]
PAGE = (SITE / "results.html").read_text()


def _csv(part):
    with (ROOT / "results" / f"portfolio_{part}.csv").open() as f:
        return list(csv.DictReader(f))


B, C = _csv("b"), _csv("c")


def val(rows, year, rule, key="wealth"):
    return float(next(r[key] for r in rows if r["year"] == year and r["rule"] == rule))


def test_page_data_is_the_saved_results():
    d = json.loads((SITE / "data" / "results_portfolio.json").read_text())
    for part, rows in (("b", B), ("c", C)):
        assert len(d[part]) == len(rows)
        for got, want in zip(d[part], rows):
            assert got["rule"] == want["rule"] and got["year"] == want["year"]
            for k, v in want.items():
                if v not in ("", "True", "False") and k not in ("year", "start", "end", "rule"):
                    assert got[k] == pytest.approx(float(v), rel=1e-12)
    assert "Binance Vision" in d["credit"] and "CC BY-NC-SA 4.0" in d["credit"]


def test_every_promise_held():
    """The page says 0 days below the floor: every saved check is True."""
    checks = [r[k] for r in B + C for k in ("floor_ok", "worst_ok", "bound_ok") if r.get(k)]
    assert len(checks) > 60 and set(checks) == {"True"}


def test_page_claims_about_baselines_and_fees():
    for y in YEARS:  # rebalancing equally beat buy-and-hold every year, with and without fees
        assert val(C, y, "rebalance-equal") > val(C, y, "buy-and-hold")
        assert val(C, y, "rebalance-equal", "after_fees") > val(C, y, "buy-and-hold", "after_fees")
    beat = [y for y in YEARS if val(B, y, "RAM + ML ranking") > val(B, y, "rebalance-equal")]
    beat_fees = [y for y in YEARS if val(B, y, "RAM + ML ranking", "after_fees") > val(B, y, "rebalance-equal", "after_fees")]
    assert len(beat) == 2 and beat_fees == ["2024"]
    assert "2 of 5 years without fees, and only in 2024 after fees" in PAGE
    for y in YEARS:  # POP with the trees: trades half to three-quarters as much as MOP and ends above it after fees
        ratio = val(C, y, "POP + ML (plans for fees)", "turnover") / val(C, y, "MOP + ML", "turnover")
        assert 0.5 <= ratio <= 0.75
        assert val(C, y, "POP + ML (plans for fees)", "after_fees") > val(C, y, "MOP + ML", "after_fees")
        # with a perfect forecast POP ends below MOP-with-fees-after-the-fact
        assert val(C, y, "POP + perfect (oracle, plans for fees)") < val(C, y, "MOP + perfect (oracle)", "after_fees")
        # MOP beats RAM and stays above Theorem 3.4's minimum
        assert val(C, y, "MOP + perfect (oracle)") > val(C, y, "RAM + perfect (oracle)")
        assert val(C, y, "MOP + perfect (oracle)") >= val(C, y, "MOP + perfect (oracle)", "bound")
    hits = [val(B, y, "RAM + ML ranking", "top_hit") for y in YEARS]
    assert 0.11 <= min(hits) and max(hits) <= 0.17


def test_market_file_holds_statistics_only():
    m = json.loads((SITE / "data" / "portfolio_market.json").read_text())
    assert m["coins"] == ["BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "LTC", "LINK"]
    assert set(m) == {"coins", "days", "period", "mean", "sd", "corr", "credit"}
    c = np.array(m["corr"])
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1) and np.all(np.linalg.eigvalsh(c) > 0)
    assert all(0.01 < s < 0.1 for s in m["sd"]) and "Binance Vision" in m["credit"]


@pytest.fixture(scope="module")
def market():
    pp.load_market(str(SITE / "data" / "portfolio_market.json"))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_playground_keeps_the_promises_without_fees(market, seed, p):
    r = pp.simulate(seed, p, 0.0, days=120)
    assert r["floor_ok"] == {"RAM": True, "MOP": True}
    if p == 1.0:
        assert r["final"]["MOP"] >= r["mop_perfect_bound"] * (1 - 1e-9)
        assert r["top_hit"] == 1.0
        assert r["final"]["MOP"] >= r["final"]["RAM"] * (1 - 1e-9)


def test_playground_forecast_is_exact_at_p_1_and_ordered_like_the_ranking(market):
    x = pp.market(5, 30)
    rk = np.argsort(-x, axis=1)
    assert np.allclose(pp.forecast_from_ranking(x, rk), x)
    rng = np.random.default_rng(0)
    rk2 = np.array([rng.permutation(8) for _ in range(30)])
    y = pp.forecast_from_ranking(x, rk2)
    assert np.all(np.diff(np.take_along_axis(y, rk2, axis=1), axis=1) <= 0)


def test_playground_with_fees_and_pop(market):
    r = pp.simulate(1, 0.8, 0.001, days=40, include_pop=True)
    assert set(r["paths"]) == {"Buy and hold", "Rebalance equally", "RAM", "MOP", "POP"}
    assert r["floor_ok"]["POP"] is True
    assert set(pp.simulate(1, 0.8, 0.001, days=40)["paths"]) == {"Buy and hold", "Rebalance equally", "RAM", "MOP"}


def test_page_credits_and_wiring():
    for s in ("Zhang, Zhao and Zomaya, NeurIPS 2025", "Zhang, Zhao and Zomaya, NeurIPS 2026", "Binance Vision",
              "TrustDial's own addition", 'src="assets/portfolio.js"', 'id="ppStart"', 'id="ppStart2"', "Coming next"):
        assert (s in PAGE) == (s != "Coming next"), s
