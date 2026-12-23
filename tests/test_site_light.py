"""The website stays light to read, and says who made it."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "site"
PAGES = sorted(SITE.glob("*.html"))
VOID = {"meta", "link", "img", "input", "br", "hr", "path", "line", "circle", "rect", "stop"}


class _OnScreen(HTMLParser):
    """Counts the words a visitor sees before opening anything: not in a closed fold, a hidden hint or a drawing."""

    def __init__(self):
        super().__init__()
        self.stack, self.words = [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in VOID:
            return
        away = tag in ("script", "style", "svg", "head", "option") or "hidden" in a or (tag == "details" and "open" not in a)
        self.stack.append((tag, away))

    def handle_endtag(self, tag):
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, data):
        tags = [t for t, _ in self.stack]
        away = [i for i, (_, x) in enumerate(self.stack) if x]
        summary = tags[-1:] == ["summary"] and len(away) == 1 and tags[away[0]] == "details"
        if not away or summary:
            self.words += len(data.split())


def on_screen(html):
    p = _OnScreen()
    p.feed(html)
    return p.words


# Before explanations moved into folds, these pages held about 1,480, 1,440, 3,550, 1,460 and 2,480 words on screen.
@pytest.mark.parametrize("name,limit", [("index.html", 850), ("playground.html", 700), ("papers.html", 750), ("glossary.html", 550)])
def test_pages_stay_light(name, limit):
    assert on_screen((SITE / name).read_text()) <= limit


def test_each_results_topic_stays_light():
    text = (SITE / "results.html").read_text()
    panels = re.findall(r'<section class="panel"[^>]*>(.*?)</section>', text, re.S)
    tabs = re.findall(r'<a href="#([^"]+)">', re.search(r'<nav class="tabs".*?</nav>', text, re.S).group(0))
    assert len(panels) == len(tabs) >= 4
    for tab, panel in zip(tabs, panels):
        assert f'id="{tab}"' in panel
        assert on_screen(panel) <= 450, tab


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_names_its_author(page):
    text = page.read_text()
    assert '<meta name="author" content="Andisha Safdariyan">' in text
    header, footer = text[: text.index("</header>")], text[text.index("<footer"):]
    assert "by Andisha Safdariyan" in header and "Built by <b>Andisha Safdariyan</b>" in footer
    assert "did not invent" in footer  # credit stays honest: the rules are the papers' work
    assert '<script src="assets/site.js"></script>' in text


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_question_mark_opens_a_real_hint(page):
    text = page.read_text()
    for hint in re.findall(r'class="q"[^>]*aria-controls="([^"]+)"', text):
        assert re.search(rf'id="{hint}" hidden', text), hint
