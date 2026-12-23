"""The website's Results page: its data file agrees with the saved results it is built from."""

import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DATA = json.loads((SITE / "data" / "results_conversion.json").read_text())
SUMMARIES = {"ours": ROOT / "results" / "benchmark_summary.csv", "sun": ROOT / "results" / "benchmark_summary_sun_crash.csv"}


@pytest.mark.parametrize("test", ["ours", "sun"])
def test_all_week_numbers_are_the_saved_summary(test):
    summ = list(csv.DictReader(SUMMARIES[test].open()))
    got = {(e["asset"], e["forecaster"], e["crash"], e["rule"]): e for e in DATA["benchmark"][test]}
    assert len(got) == len(summ)
    for s in summ:
        e = got[(s["asset"], s["forecaster"], float(s["crash_prob"]), s["rule"])]
        assert e["family"] == s["family"] and e["all"]["n"] == int(s["n"])
        for k in ("mean", "mean_share", "p95", "worst"):
            assert e["all"][k] == pytest.approx(float(s[k]), abs=1e-6)
        assert e["all"]["violations"] == int(s["bound_violations"]) == 0
        assert e["in_range"]["n"] == int(s["in_range_weeks"])


def test_in_range_numbers_match_the_write_up_table():
    """results/week5a_table.md (and docs/WRITEUP.md) give mean / p95 / worst on in-range weeks, forecast gbm-q0.3."""
    text = (ROOT / "results" / "week5a_table.md").read_text()
    cols = [("BTCUSDT", 0.0), ("BTCUSDT", 0.3), ("ETHUSDT", 0.0), ("ETHUSDT", 0.3)]
    got = {(e["asset"], e["crash"], e["rule"]): e["in_range"] for e in DATA["benchmark"]["ours"]
           if e["forecaster"] in ("gbm-q0.3", "-")}
    rows = 0
    for line in text.splitlines():
        m = re.match(r"\| ([^|]+) \| (.+) \|$", line)
        if not m or m.group(1).strip() in ("Rule", "---"):
            continue
        rule, cells = m.group(1).strip(), [c.strip() for c in m.group(2).split("|")]
        for (asset, crash), cell in zip(cols, cells):
            st = got[(asset, crash, rule)]
            assert [round(st[k], 3) for k in ("mean", "p95", "worst")] == [float(v) for v in cell.split(" / ")], (rule, asset, crash)
        rows += 1
    assert rows == 9


def test_weekly_spread_is_ordered():
    for test in DATA["benchmark"].values():
        for e in test:
            for st in (e["all"], e["in_range"]):
                q = st["q"]
                assert 1 - 1e-9 <= q[0] <= q[1] <= q[2] <= q[3] <= q[4] <= st["worst"]
                assert q[4] == pytest.approx(st["p95"])


def test_lambda_study_is_the_saved_csv_and_backs_the_page_text():
    saved = list(csv.DictReader((ROOT / "results" / "lambda_study.csv").open()))
    assert len(DATA["lambda_study"]) == len(saved)
    for e, s in zip(DATA["lambda_study"], saved):
        assert (e["asset"], e["family"], e["method"]) == (s["asset"], s["family"], s["method"])
        for k in ("mean", "mean_share", "p95", "worst", "mean_lambda", "regret"):
            assert e[k] == pytest.approx(float(s[k]), abs=1e-6)
    # the claims written on the page
    groups = {}
    for e in DATA["lambda_study"]:
        groups.setdefault((e["asset"], e["forecaster"], e["crash"], e["family"]), {})[e["method"]] = e
    assert len(groups) == 36
    best = [g["best-in-hindsight"]["mean_lambda"] for g in groups.values()]
    assert min(best) == pytest.approx(0) and max(best) == pytest.approx(1)
    for g in groups.values():
        hedge = next(v for k, v in g.items() if k.startswith("hedge"))
        assert hedge["worst"] <= max(g[f"fixed lam={x}"]["worst"] for x in ("0", "0.5", "1")) + 1e-9
        assert hedge["regret"] <= hedge["regret_bound"]
    for (asset, fc, crash, fam), g in groups.items():  # for Sun et al. and ADA-PO, full trust has the worst tail under crashes
        if crash > 0 and fam != "profile":
            assert g["fixed lam=0"]["worst"] >= max(v["worst"] for v in g.values()) - 1e-9, (asset, fc, crash, fam)
    for fc in ("last-week-max", "gbm-q0.3"):  # ...but not for PROFILE on BTC, where λ = 1 is a little worse
        for crash in (0.1, 0.3):
            g = groups[("BTCUSDT", fc, crash, "profile")]
            assert g["fixed lam=1"]["worst"] > g["fixed lam=0"]["worst"]


def test_average_share_and_regret_agree():
    """The page's "average week" is the mean of the weekly shares, so the best λ in hindsight has the highest one
    of the fixed settings, and regret per week is exactly the gap between two of the averages on the page."""
    groups = {}
    for e in DATA["lambda_study"]:
        groups.setdefault((e["asset"], e["forecaster"], e["crash"], e["family"]), []).append(e)
    for g in groups.values():
        best = next(e for e in g if e["method"] == "best-in-hindsight")["mean_share"]
        for e in g:
            assert e["regret"] / e["weeks"] == pytest.approx(best - e["mean_share"], abs=2e-6)
            assert e["mean_share"] <= best + 1e-6
    for test in DATA["benchmark"].values():
        for e in test:
            for st in (e["all"], e["in_range"]):
                assert 1 / st["mean"] <= st["mean_share"] + 1e-6 and 1 / st["worst"] <= st["mean_share"] <= 1
    js = (SITE / "assets" / "results.js").read_text()
    assert not re.search(r"(share|pct)\([\w.]*mean\)", js), "an average share must come from mean_share, not 1 / mean ratio"


def test_page_credits_the_data_and_loads_its_files():
    html = (SITE / "results.html").read_text()
    assert "Binance Vision" in html and "CC BY-NC-SA 4.0" in html and "not affiliated" in html
    js = (SITE / "assets" / "results.js").read_text()
    for data in re.findall(r'"(data/[^"]+\.json)"', js):
        assert (SITE / data).exists(), data
