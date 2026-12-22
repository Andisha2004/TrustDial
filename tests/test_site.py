"""The website in site/: its data files are up to date and its pages are complete."""

import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path.insert(0, str(ROOT / "examples"))
import build_site  # noqa: E402

sys.path.remove(str(ROOT / "examples"))
PAGES = sorted(SITE.glob("*.html"))


@pytest.fixture(scope="module")
def built():
    return build_site.build()


def test_data_files_are_up_to_date(built):
    for name, obj in built.items():
        assert (SITE / "data" / name).read_text() == build_site.dump(obj), f"{name} is stale: run examples/build_site.py"


def test_home_example_keeps_the_proven_bounds(built):
    ex = built["home_example.json"]
    theta = ex["U"] / ex["L"]
    i_p = ex["peaks"].index(ex["P"])
    for e in ex["by_lambda"]:
        r = e["ratios"]
        assert max(r["dial"]) <= e["robustness"] * (1 + 1e-6)          # safety net holds wherever the peak lands
        assert r["dial"][i_p] <= e["consistency"] * (1 + 2e-3)         # near its promise when the forecast is right
        assert max(r["follow"]) <= theta * (1 + 1e-9) and r["follow"][i_p] == pytest.approx(1.0)
        assert max(r["ignore"]) <= ex["by_lambda"][-1]["robustness"] * (1 + 1e-6)
        assert min(min(v) for v in r.values()) >= 1 - 1e-9
        for c in e["curves"].values():
            assert all(0 <= a <= b <= 1 + 1e-9 for a, b in zip(c, c[1:]))
    assert ex["by_lambda"][-1]["ratios"]["dial"] == pytest.approx(ex["by_lambda"][-1]["ratios"]["ignore"], rel=1e-3)


def test_home_findings_come_from_the_benchmark(built):
    f = built["home_findings.json"]
    assert f["bound_violations"] == 0
    w = f["worst_week"]
    assert w["follow"]["worst_ratio"] > w["profile"]["worst_ratio"] > w["twap"]["worst_ratio"]  # the order the page describes


class _Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        for k in ("href", "src"):
            if a.get(k):
                self.refs.append(a[k])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_local_link_and_file_exists(page):
    p = _Refs()
    p.feed(page.read_text())
    for ref in p.refs:
        if re.match(r"^(https?:|mailto:)", ref):
            continue
        path, _, frag = ref.partition("#")
        if path:
            assert (page.parent / path).exists(), f"{page.name} links to missing {path}"
        if frag and not path:
            assert frag in p.ids, f"{page.name} links to missing #{frag}"
    js = " ".join((SITE / "assets" / s).read_text() for s in ("home.js",) if page.name == "index.html")
    for data in re.findall(r'"(data/[^"]+\.json)"', js):
        assert (SITE / data).exists(), data


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_the_same_menu(page):
    menu = re.search(r'<nav class="menu".*?</nav>', page.read_text(), re.S).group(0)
    for name in ("Home", "Playground", "Results", "Papers", "Glossary"):
        assert name in menu
    assert menu.count('aria-current="page"') == 1


def test_no_raw_market_data_in_the_site():
    big = [p for p in SITE.rglob("*") if p.is_file() and p.stat().st_size > 500_000]
    assert not big, f"unexpectedly large files in site/: {big}"
