"""The demo page's Python side, and its copy of the package."""

import filecmp
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"
sys.path.insert(0, str(DEMO))
import demo  # noqa: E402  (docs/demo/demo.py, imports the installed trustdial)

sys.path.remove(str(DEMO))


def test_demo_copy_matches_the_library():
    src = ROOT / "src" / "trustdial"
    names = sorted(p.name for p in src.glob("*.py"))
    assert (DEMO / "trustdial" / "FILES.txt").read_text().split() == names, "run examples/build_demo.py"
    for n in names:
        assert filecmp.cmp(src / n, DEMO / "trustdial" / n, shallow=False), f"{n} differs: run examples/build_demo.py"


@pytest.mark.parametrize("kind", ["rise-crash", "random"])
@pytest.mark.parametrize("lam", [0.0, 0.3, 1.0])
def test_simulate_respects_guarantees(kind, lam):
    L, U, P = 1.0, 100.0, 67.8
    for peak in [20.0, 0.95 * P, P, 80.0, 100.0]:
        out = demo.simulate(L, U, P, lam, peak, kind=kind, seed=3, n=200)
        assert out["best"] == pytest.approx(peak)
        r = out["guarantees"]["robustness"]
        for name, res in out["rules"].items():
            assert res["cum_sold"][-1] == pytest.approx(1.0)
            assert np.all(np.diff(res["cum_sold"]) >= -1e-12)
            assert res["ratio"] >= 1 - 1e-9
            if name in ("Sun et al.", "PROFILE", "ADA-PO"):
                assert res["ratio"] <= r * (1 + 1e-6)


def test_follow_forecast_is_perfect_when_the_forecast_is_exact():
    out = demo.simulate(1.0, 100.0, 50.0, 0.5, 50.0, kind="rise-crash")
    assert out["rules"]["Follow the forecast"]["ratio"] == pytest.approx(1.0)


def test_selling_curves_are_monotone_shares():
    s = demo.selling_curves(1.0, 100.0, 67.8, 0.5)
    assert len(s["levels"]) == len(next(iter(s["curves"].values())))
    for c in s["curves"].values():
        c = np.array(c)
        assert np.all((c >= 0) & (c <= 1 + 1e-12)) and np.all(np.diff(c) >= -1e-12)


def test_ratio_vs_peak_matches_the_writeup_setup():
    L, U, P, r = 1.0, 100.0, 67.8, 4.0
    a = demo.sun_one_way_tradeoff(U / L, 1.0)[1]  # alpha*
    lam = 1 - (r - a) / (U / L - a)
    out = demo.ratio_vs_peak(L, U, P, lam, 0.1, points=40, n=2000)
    pk = np.array(out["peaks"])
    band = (pk >= 0.9 * P) & (pk < 1.1 * P)
    prof = np.array(out["ratios"]["PROFILE"])
    assert prof[band].max() <= out["guarantees"]["profile_ratios"][1] * (1 + 1e-6)
    for k in out["ratios"]:
        assert max(out["ratios"][k]) <= r * (1 + 1e-6)


def test_bad_inputs():
    with pytest.raises(ValueError):
        demo.simulate(1.0, 100.0, 150.0, 0.5, 50.0)
    with pytest.raises(ValueError):
        demo.price_path(1.0, 100.0, 50.0, kind="zigzag")
