"""The website's Papers page: one card per implemented paper, with its verified authors and official links."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
PAGE = (SITE / "papers.html").read_text()

# id: (authors as on the official page, venue, links checked on 2026-12-22)
PAPERS = {
    "elyaniv2001": (["El-Yaniv", "Fiat", "Karp", "Turpin"], "Algorithmica", ["https://doi.org/10.1007/s00453-001-0003-0"]),
    "sun2021": (["Bo Sun", "Russell Lee", "Mohammad Hajiesmaili", "Adam Wierman", "Danny H. K. Tsang"], "NeurIPS 2021",
                ["https://papers.neurips.cc/paper_files/paper/2021/hash/55a988dfb00a914717b3000a3374694c-Abstract.html",
                 "https://arxiv.org/abs/2109.01556"]),
    "elenter2024": (["Alex Elenter", "Spyros Angelopoulos", "Christoph Dürr", "Yanni Lefki"], "NeurIPS 2024",
                    ["https://papers.neurips.cc/paper_files/paper/2024/hash/11c6625b0481a7d5625831369f6b7c82-Abstract-Conference.html",
                     "https://arxiv.org/abs/2408.04122"]),
    "zhang2025": (["Ziliang Zhang", "Tianming Zhao", "Albert Y. Zomaya"], "NeurIPS 2025",
                  ["https://papers.neurips.cc/paper_files/paper/2025/hash/76981cb7a06b5ad53639f5bbe9924388-Abstract-Conference.html",
                   "https://github.com/mroymd/OPML"]),
    "zhang2026": (["Ziliang Zhang", "Tianming Zhao", "Albert Y. Zomaya"], "NeurIPS 2026", ["https://openreview.net/forum?id=fRxSvIiNAR"]),
}


def card(pid):
    m = re.search(rf'<article class="card paper" id="{pid}">(.*?)</article>', PAGE, re.S)
    assert m, pid
    return m.group(1)


def test_one_card_per_paper_with_authors_venue_and_links():
    assert PAGE.count('<article class="card paper"') == len(PAPERS)
    for pid, (authors, venue, links) in PAPERS.items():
        c = card(pid)
        for a in authors:
            assert a in c, (pid, a)
        assert venue in c, pid
        for url in links:
            assert f'href="{url}"' in c, (pid, url)
        for h in ("What it proved", "What TrustDial built", "What our checks found"):
            assert h in c, (pid, h)
        assert f'href="#{pid}"' in PAGE  # the timeline links to it


def test_honest_framing_and_credits():
    assert "did not invent" in PAGE
    assert "no licence, so used only as a reference" in card("zhang2025")
    assert "our addition, not the paper's" in card("zhang2025")
    # the numbers quoted from our checks match the write-up and the README
    writeup, readme = (ROOT / "docs" / "WRITEUP.md").read_text(), (ROOT / "README.md").read_text()
    assert "14.0%" in writeup and "22%" in writeup and "14% on average, against 22%" in card("elenter2024")
    assert "3.6 to 40 times" in (ROOT / "results" / "portfolio_c_table.md").read_text() and "3.6 to 40 times" in card("zhang2026")
    assert "all 12 stock groups" in readme and "all 12 stock groups" in card("zhang2025")


def test_no_page_still_says_coming_soon():
    for page in SITE.glob("*.html"):
        assert "soon" not in page.read_text().lower(), page.name
