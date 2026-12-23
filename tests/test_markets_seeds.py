"""The seeds and other-markets study (examples/week6_markets_seeds.py), its saved results and the website section."""

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from trustdial import gbm_path, rolling_windows
from trustdial.benchmark import default_rules, run_benchmark
from trustdial.predictors import LastWindowMax

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("week6", ROOT / "examples" / "week6_markets_seeds.py")
week6 = importlib.util.module_from_spec(_spec)
sys.modules["week6"] = week6
_spec.loader.exec_module(week6)

LINES = list(csv.DictReader((ROOT / "results" / "markets_seeds_summary.csv").open()))
INFOS = list(csv.DictReader((ROOT / "results" / "markets_data.csv").open()))
SITE = json.loads((ROOT / "site" / "data" / "results_markets.json").read_text())
NINE = [m for m in SITE["markets"] if m["market"] != "Bitcoin (daily)"]


def lines(**want):
    return [e for e in LINES if all(e[k] == v for k, v in want.items())]


@pytest.mark.parametrize("seed", [0, 7])
def test_the_shortcut_gives_exactly_what_run_benchmark_gives(seed):
    """Picking between each week's crashed and uncrashed score is the same as rerunning the benchmark."""
    W = 40
    s = gbm_path(W * 30, 100.0, 0.01, np.random.default_rng(3))
    weeks = list(rolling_windows(s, W, bounds="trailing", lookback=4, margin=0.1))
    fc = {"last": [LastWindowMax().predict(s, w.start, W) for w in weeks]}
    rules = default_rules(lams=(0.5,))
    fast = week6.by_rule(run_benchmark("SYN", weeks, fc, rules, crash_probs=(0.0, 1.0)))
    slow = run_benchmark("SYN", weeks, fc, rules, crash_probs=(0.3,), seed=seed)
    for (rule, f), assets in fast.items():
        want = [r.ratio for r in slow if (r.rule, r.forecaster) == (rule, f)]
        np.testing.assert_array_equal(week6.scores(assets, 0.3, seed, in_range=False), want)


def test_seed_0_reproduces_the_published_benchmark():
    names = {"BTCUSDT": "Bitcoin", "ETHUSDT": "Ethereum"}
    checked = 0
    for s in csv.DictReader((ROOT / "results" / "benchmark_summary.csv").open()):
        for e in lines(market=names[s["asset"]], rule=s["rule"], forecaster=s["forecaster"], windows="all",
                       crash_prob=s["crash_prob"]):
            assert 1 / float(s["worst"]) == pytest.approx(float(e["worst_share_seed0"]), abs=1e-6)
            assert 1 / float(s["p95"]) == pytest.approx(float(e["p95_share_seed0"]), abs=1e-6)
            if "mean_share" in s:
                assert float(s["mean_share"]) == pytest.approx(float(e["mean_share_seed0"]), abs=1e-6)
            checked += 1
    assert checked == 174


def test_average_is_the_mean_of_the_weekly_shares():
    st = week6.share_stats(np.array([1.0, 2.0]))
    assert st["mean_share"] == pytest.approx(0.75) and st["worst_share"] == pytest.approx(0.5)


def test_official_prices_skip_blank_and_non_positive_days_and_turn_rates_round():
    assert week6.parse_official("Date,Price\n2020-04-20,-36.98\n2020-04-17,18.31\n2020-04-21,\n2020-04-22,13.64\n")[1].tolist() == [18.31, 13.64]
    dates, p = week6.parse_official("Date,Country,Exchange rate\n2020-01-02,Japan,100\n2020-01-02,Euro,0.9\n", "Japan")
    assert dates == ["2020-01-02"] and p.tolist() == [0.01]


def test_no_guarantee_was_broken():
    assert LINES and all(int(e["bound_violations"]) == 0 for e in LINES)
    assert all(int(e["seeds"]) == (1000 if float(e["crash_prob"]) else 1) for e in LINES)


def test_site_data_is_up_to_date():
    assert SITE == json.loads(json.dumps(week6.site_data(LINES, INFOS)))
    assert len(NINE) == 9 and SITE["seeds"] == 1000


def test_the_claims_on_the_page_and_in_the_readme_match_the_results():
    profile = lambda **k: lines(rule="profile(lam=0.5)", **k)
    # 30% crashes: PROFILE's bad week beats following the forecast in every seed, market and forecast
    assert all(float(e["p95_share_beats_follow"]) == 1 for e in profile(crash_prob="0.3"))
    # 10% crashes, with the forecast the page uses
    wins = {e["market"]: float(e["p95_share_beats_follow"])
            for e in profile(crash_prob="0.1", forecaster="gbm-q0.3", windows="in_range")}
    assert all(wins[m] >= 0.99 for m in ("Bitcoin", "Ethereum", "US companies", "Crude oil", "Natural gas"))
    assert 0.45 < wins["Japanese yen"] < 0.55
    assert all(0.28 < wins[m] < 0.38 for m in ("Gold", "Euro", "British pound"))
    get = lambda m, rule, stat: m["rules"][rule][stat][0]
    assert {m["market"] for m in NINE if get(m, "follow", "average") > get(m, "profile", "average")} == \
        {"Gold", "Euro", "British pound", "Japanese yen"}
    assert all(get(m, "twap", "bad") > get(m, "profile", "bad") for m in NINE)
    assert [m["market"] for m in NINE if get(m, "twap", "average") < get(m, "profile", "average")] == ["Natural gas"]
    assert next(m["windows"] for m in NINE if m["market"] == "US companies") == 157
    readme = (ROOT / "README.md").read_text()
    for m in SITE["markets"]:
        cells = [f"{100 * get(m, r, 'bad'):.1f}% / {100 * get(m, r, 'average'):.1f}%" for r in ("follow", "profile", "twap")]
        assert f"| {m['market']} | {m['windows']} | " + " | ".join(cells) + " |" in readme


def test_the_page_draws_the_section_and_credits_every_source():
    html = (ROOT / "site" / "results.html").read_text()
    section = html[html.index('id="markets-section"'):]
    section = section[:section.index("</section>")]
    for words in ("Binance Vision", "U.S. Energy Information Administration", "Federal Reserve"):
        assert words in section
    assert 'src="assets/markets.js"' in html
    js = (ROOT / "site" / "assets" / "markets.js").read_text()
    for i in re.findall(r'getElementById\("([^"]+)"\)', js):
        assert f'id="{i}"' in html, i
