"""The glossary page and the plain-word pop-ups that point into it."""
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
GLOSSARY = (SITE / "glossary.html").read_text()
IDS = set(re.findall(r'<div class="gl" id="([^"]+)"><dt>[^<]+</dt><dd>[^<]+</dd></div>', GLOSSARY))


def test_every_entry_has_a_term_and_a_plain_definition():
    entries = re.findall(r'<div class="gl" id="[^"]+">', GLOSSARY)
    assert len(entries) == len(IDS) >= 50  # every entry parses as one <dt> and one plain-text <dd>
    for d in re.findall(r"<dd>([^<]+)</dd>", GLOSSARY):
        assert len(d.split()) <= 75, d  # short enough to read in a pop-up


def test_every_underlined_word_points_at_a_real_entry():
    used = set()
    for page in SITE.glob("*.html"):
        text = page.read_text()
        for frag in re.findall(r'<a class="term" href="glossary\.html#([^"]+)">', text):
            assert frag in IDS, f"{page.name} points at missing glossary entry #{frag}"
            used.add(frag)
        if 'class="term"' in text:
            assert '<script src="assets/terms.js"></script>' in text, page.name
    assert len(used) >= 40


def test_the_home_pitch_numbers_match_the_saved_results():
    import json
    home = (SITE / "index.html").read_text()
    f = json.loads((SITE / "data" / "home_findings.json").read_text())["worst_week"]
    got = {k: round(100 / f[k]["worst_ratio"]) for k in ("follow", "profile", "twap")}
    assert got == {"follow": 62, "profile": 76, "twap": 82} and f["follow"]["weeks"] == 243
    assert f["follow"]["forecaster"] == "last-week-max"
    for v in got.values():
        assert f"<b>{v}%</b>" in home
    assert "worst week out of 243 real Bitcoin weeks" in home and "last week's high as the forecast" in home
    rows = json.loads((SITE / "data" / "results_conversion.json").read_text())["benchmark"]["ours"]
    calm = [100 * e["in_range"]["mean_share"] for e in rows if e["crash"] == 0]
    assert round(min(calm)) == 94 and round(max(calm)) == 96 and "94–96%" in home


def test_every_chart_says_what_it_shows_and_what_it_tells_us():
    """On screen: one short line on reading the chart and one on what it means. The full explanation is one click away."""
    for name in ("index.html", "playground.html", "results.html"):
        text = (SITE / name).read_text()
        charts = re.findall(r'<svg class="plot[^"]*" id="([^"]+)"', text)
        assert charts, name
        for cid in charts:
            i = text.index(f'id="{cid}"')
            card = text.rfind('<div class="card', 0, i)
            nxt = text.find('<div class="card', i)
            body = text[card: nxt if nxt > 0 else len(text)]
            fold = re.search(r'<details class="more"><summary>[^<]+</summary>(.*?)</details>', body, re.S)
            assert fold and "<b>What it shows:</b>" in fold.group(1) and "<b>How to read it:</b>" in fold.group(1), (name, cid)
            for pattern in (r'<p class="sub">(.*?)</p>', r'<p class="takeaway"><b>What it tells us:</b>(.*?)</p>'):
                short = re.search(pattern, body, re.S)
                assert short and 4 <= len(re.sub(r"<[^>]+>", "", short.group(1)).split()) <= 35, (name, cid, pattern)
