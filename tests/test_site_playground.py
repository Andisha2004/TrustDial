"""The website's Playground: its Python side, its copy of the package, and its data files."""

import filecmp
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path.insert(0, str(SITE / "py"))
import playground as pg  # noqa: E402  (site/py/playground.py, imports the installed trustdial)

sys.path.remove(str(SITE / "py"))
REAL = {a: SITE / "data" / "real_weeks" / f"{a}.json" for a in ("BTCUSDT", "ETHUSDT")}


def test_site_copy_matches_the_library():
    src = ROOT / "src" / "trustdial"
    dst = SITE / "py" / "trustdial"
    names = sorted(p.name for p in src.glob("*.py"))
    assert (dst / "FILES.txt").read_text().split() == names, "run examples/build_site.py"
    for n in names:
        assert filecmp.cmp(src / n, dst / n, shallow=False), f"{n} differs: run examples/build_site.py"


@pytest.mark.parametrize("kind", ["rise-crash", "random"])
@pytest.mark.parametrize("lam", [0.0, 0.3, 1.0])
def test_made_up_paths_keep_every_promise(kind, lam):
    L, U, P = 1.0, 100.0, 67.8
    for peak in [20.0, 0.95 * P, P, 80.0, 100.0]:
        out = pg.simulate(L, U, P, lam, peak, kind=kind, seed=3, n=200)
        assert out["best"] == pytest.approx(peak)
        for name, res in out["rules"].items():
            assert res["cum_sold"][-1] == pytest.approx(1.0)
            assert np.all(np.diff(res["cum_sold"]) >= -1e-12)
            assert 1 - 1e-9 <= res["ratio"] <= out["guarantees"]["promise"][name] * (1 + 1e-6), name


def test_follow_forecast_is_perfect_when_the_forecast_is_exact():
    out = pg.simulate(1.0, 100.0, 50.0, 0.5, 50.0, kind="rise-crash")
    assert out["rules"]["Follow the forecast"]["ratio"] == pytest.approx(1.0)


def test_simulated_crypto_week_is_set_up_like_the_benchmark():
    wk = pg.crypto_week(0.0015, seed=4)
    assert len(wk["prices"]) == pg.WEEK and wk["L"] < wk["U"] and wk["L"] <= wk["forecast"] <= wk["U"]
    out = pg.simulate(0, 0, wk["forecast"], 0.5, kind="crypto", sigma=0.0015, seed=4)
    assert out["L"] == wk["L"] and out["steps"] == pg.WEEK
    assert set(out["rules"]) == set(pg.RULES)
    if out["in_range"]:
        for name, res in out["rules"].items():
            assert res["ratio"] <= out["guarantees"]["promise"][name] * (1 + 1e-6), name


def test_a_crash_drops_only_the_end_of_the_week():
    a = pg.simulate(0, 0, 100.0, 0.5, kind="crypto", sigma=0.0015, seed=2)
    b = pg.simulate(0, 0, 100.0, 0.5, kind="crypto", sigma=0.0015, seed=2, crash=True, crash_tail=0.0)
    assert b["last"] == pytest.approx(b["L"]) and a["prices"][:-1] == b["prices"][:-1]


def test_rule_choice_and_selling_curves():
    out = pg.simulate(1.0, 100.0, 50.0, 0.5, 40.0, rules=["PROFILE", "Sell evenly"])
    assert set(out["rules"]) == {"PROFILE", "Sell evenly"}
    sc = pg.selling_curves(1.0, 100.0, 50.0, 0.5, rules=["PROFILE", "Sell evenly"])
    assert set(sc["curves"]) == {"PROFILE"}  # selling evenly has no price threshold
    for c in pg.selling_curves(1.0, 100.0, 67.8, 0.5)["curves"].values():
        c = np.array(c)
        assert np.all((c >= 0) & (c <= 1 + 1e-12)) and np.all(np.diff(c) >= -1e-12)
    with pytest.raises(ValueError):
        pg.simulate(1.0, 100.0, 50.0, 0.5, 40.0, rules=[])


def test_ratio_vs_peak_stays_within_the_promise():
    out = pg.ratio_vs_peak(1.0, 100.0, 67.8, 0.5, 0.1, points=30, n=1000)
    for name, rs in out["ratios"].items():
        assert max(rs) <= out["guarantees"]["promise"][name] * (1 + 1e-6), name


@pytest.mark.parametrize("asset", sorted(REAL))
def test_real_week_extract_is_credited_and_set_up_like_the_benchmark(asset):
    d = json.loads(REAL[asset].read_text())
    assert d["license"] == "CC BY-NC-SA 4.0" and "Binance Vision" in d["source"]
    assert len(d["weeks"]) == 20
    for w in d["weeks"]:
        assert len(w["close"]) == pg.WEEK and 0 < w["L"] < w["U"] and w["L"] <= w["forecast"] <= w["U"] * (1 + 1e-9)
    lic = (REAL[asset].parent / "LICENSE.md").read_text()
    assert "CC BY-NC-SA 4.0" in lic and "Binance Vision" in lic and "not affiliated" in lic


def test_real_week_runs_through_the_playground():
    i = 3
    w = pg.real_week(str(REAL["BTCUSDT"]), i)
    out = pg.simulate(0, 0, w["forecast"], 0.5, kind="real", path=str(REAL["BTCUSDT"]), index=i)
    assert out["L"] == w["L"] and out["U"] == w["U"] and out["best"] == pytest.approx(w["prices"].max())
    for res in out["rules"].values():
        assert res["cum_sold"][-1] == pytest.approx(1.0) and res["ratio"] >= 1 - 1e-9


def test_calibration_file_has_what_the_page_reads():
    d = json.loads((SITE / "data" / "crypto_weeks.json").read_text())
    for a in ("BTCUSDT", "ETHUSDT"):
        s = d["assets"][a]["sigma_5min"]
        assert 0 < s["calm"] < s["typical"] < s["wild"] < 0.05


def test_build_preview_packs_pyodide_for_hosts_that_refuse_archives(tmp_path):
    """examples/build_preview.py makes a copy that fetches only its own text, wasm and script files."""
    import base64
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("build_preview", ROOT / "examples" / "build_preview.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pyo = tmp_path / "pyodide"
    pyo.mkdir()
    wheel = "numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl"
    for name in mod.COPY:
        (pyo / name).write_bytes(b"x")
    (pyo / "pyodide-lock.json").write_text(json.dumps({"packages": {"numpy": {"file_name": wheel}}}))
    (pyo / "python_stdlib.zip").write_bytes(b"PK\x03\x04stdlib")
    (pyo / wheel).write_bytes(b"PK\x03\x04numpy")
    dest = tmp_path / "preview"
    mod.build(pyo, dest, "note")
    out = dest / "pyodide"
    assert base64.b64decode((out / "python_stdlib.zip.b64.txt").read_text()) == b"PK\x03\x04stdlib"
    assert base64.b64decode((out / f"{wheel}.b64.txt").read_text()) == b"PK\x03\x04numpy"
    assert not list(dest.rglob("*.zip")) and not list(dest.rglob("*.whl")) and not list(dest.rglob("*.py"))
    assert (dest / "py" / "playground.py.txt").exists() and (dest / "py" / "trustdial" / "core.py.txt").exists()
    for page in ("playground.html", "results.html"):
        assert 'name="trustdial-pyodide" content="pyodide/" data-packed="1"' in (dest / page).read_text()
    assert 'name="claude:search" content="note"' in (dest / "index.html").read_text()
    assert "trustdial-pyodide" not in (SITE / "playground.html").read_text()  # the real site keeps using the CDN
