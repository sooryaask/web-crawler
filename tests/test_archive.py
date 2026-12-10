"""Tests for the evidence archive.

The archive exists because a finished run used to keep a citation and discard
the evidence behind it. So the tests care most about two things: that the text
used for anchoring matches what a reader will see highlighted, and that the
archive never claims evidence it does not hold.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from crawler.archive import Archive, html_to_text, page_id


class FakePage:
    def __init__(self, url, text, *, content_type="text/html; charset=utf-8", status=200):
        self.url = url
        self.final_url = url
        self.text = text
        self.content_type = content_type
        self.status = status
        self.fetched_at = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)


class FakeFinding:
    def __init__(self, url, title, summary="", endpoint=""):
        self.source_key = "boe"
        self.url = url
        self.title = title
        self.summary = summary
        self.published = None
        self.raw_endpoint = endpoint


PAGE = """<html><head><title>t</title><script>evil()</script></head><body>
<nav><ol class="list-breadcrumbs"><li>Capital buffers</li></ol></nav>
<header>Bank of England</header>
<section><h1>Capital buffers</h1>
<p>The committee raised the countercyclical buffer to 2%.</p>
<p>It will take effect next July.</p></section>
<aside>Related reading</aside><footer>Contact us</footer></body></html>"""


# --- text extraction -------------------------------------------------------

def test_scripts_and_styles_are_dropped():
    assert "evil()" not in html_to_text(PAGE)


@pytest.mark.parametrize("chrome", ["Capital buffers</li>", "Bank of England", "Related reading", "Contact us"])
def test_site_chrome_is_dropped(chrome):
    out = html_to_text(PAGE)
    bare = chrome.replace("</li>", "")
    if bare == "Capital buffers":
        assert out.count("Capital buffers") == 1, "the breadcrumb copy must be gone"
    else:
        assert bare not in out


def test_aria_roles_count_as_chrome_too():
    html = '<body><div role="navigation">Skip nav</div><p>Real content here.</p></body>'
    out = html_to_text(html)
    assert "Skip nav" not in out and "Real content here." in out


def test_block_ends_do_not_weld_words_together():
    """`</p><p>` must not invent a phrase that exists in neither paragraph."""
    out = html_to_text("<p>ends here</p><p>starts there</p>")
    assert "hereStarts" not in out and "herestarts" not in out
    assert "ends here" in out and "starts there" in out


def test_a_fragment_that_does_not_parse_still_yields_text():
    assert "hello" in html_to_text("<p>hello<p")


# --- ids -------------------------------------------------------------------

def test_page_id_is_stable_and_filesystem_safe():
    a = page_id("https://example.gov.uk/a?b=c")
    assert a == page_id("https://example.gov.uk/a?b=c")
    assert len(a) == 16 and all(c in "0123456789abcdef" for c in a)
    assert a != page_id("https://example.gov.uk/a?b=d")


# --- saving ----------------------------------------------------------------

def test_a_page_is_written_and_indexed(tmp_path):
    arc = Archive(tmp_path)
    hit = arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    assert hit is not None
    assert (tmp_path / hit.path).read_text().startswith("<html>")
    assert hit.bytes > 0 and hit.status == 200


def test_the_same_url_is_not_written_twice(tmp_path):
    arc = Archive(tmp_path)
    a = arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    b = arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    assert a == b and len(arc.pages) == 1


@pytest.mark.parametrize("ctype", ["application/pdf", "image/png", "application/json"])
def test_non_html_is_skipped(tmp_path, ctype):
    arc = Archive(tmp_path)
    assert arc.save_page(FakePage("https://x.gov.uk/a", "data", content_type=ctype)) is None
    assert arc.skipped["not-html"] == 1


def test_an_oversized_page_is_skipped_not_truncated(tmp_path):
    arc = Archive(tmp_path, max_page_mb=0.001)
    assert arc.save_page(FakePage("https://x.gov.uk/a", "x" * 5000)) is None
    assert arc.skipped["page-too-large"] == 1


def test_reaching_the_run_budget_stops_archiving_without_failing(tmp_path):
    """A run that finished with partial evidence beats one that died with none."""
    arc = Archive(tmp_path, max_total_mb=0.004)
    kept = sum(1 for i in range(12)
               if arc.save_page(FakePage(f"https://x.gov.uk/{i}", "y" * 1500)) is not None)
    assert 0 < kept < 12
    assert arc.summary()["budget_reached"] is True


def test_a_disabled_archive_writes_nothing(tmp_path):
    arc = Archive(tmp_path, enabled=False)
    assert arc.save_page(FakePage("https://x.gov.uk/a", PAGE)) is None
    assert arc.write() is None
    assert not (tmp_path / "evidence").exists()


# --- anchoring and honesty -------------------------------------------------

def test_a_finding_whose_quote_is_in_its_page_gets_an_anchor(tmp_path):
    arc = Archive(tmp_path)
    arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    e = arc.record(FakeFinding("https://x.gov.uk/a", "Capital buffers",
                               "The committee raised the countercyclical buffer to 2%."))
    assert e["evidence"] == "archived"
    assert "title" in e["anchors"] and "summary" in e["anchors"]


def test_a_quote_absent_from_its_page_is_reported_not_guessed(tmp_path):
    arc = Archive(tmp_path)
    arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    e = arc.record(FakeFinding("https://x.gov.uk/a", "A headline found nowhere in the page"))
    assert e["evidence"] == "archived-no-anchor"
    assert e["anchors"] == {}


def test_an_api_finding_is_indexed_with_its_endpoint(tmp_path):
    """It has no HTML and never will; omitting it would make the viewer's
    list disagree with the report's."""
    arc = Archive(tmp_path)
    e = arc.record(FakeFinding("https://gov.uk/x", "Some result",
                               endpoint="https://gov.uk/api/search?q=x"))
    assert e["evidence"] == "api" and e["endpoint"].endswith("q=x")


def test_a_finding_with_neither_page_nor_endpoint_is_link_only(tmp_path):
    arc = Archive(tmp_path)
    assert arc.record(FakeFinding("https://x.gov.uk/z", "Title"))["evidence"] == "link-only"


def test_the_title_anchor_skips_the_breadcrumb_and_finds_the_heading(tmp_path):
    """The reason chrome is stripped: with the nav in, the first occurrence of
    a title is its breadcrumb and the viewer highlights a nav link."""
    from crawler.anchor import TextAnchor, normalize, resolve

    arc = Archive(tmp_path)
    arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    e = arc.record(FakeFinding("https://x.gov.uk/a", "Capital buffers"))
    text = html_to_text(PAGE)
    got = resolve(text, TextAnchor.from_dict(e["anchors"]["title"]))
    assert got is not None
    assert normalize(text)[got[0]:got[1]] == "Capital buffers"
    assert normalize(text).count("Capital buffers") == 1


# --- the index -------------------------------------------------------------

def test_the_index_records_what_was_kept_and_what_was_not(tmp_path):
    arc = Archive(tmp_path, max_page_mb=0.001)
    arc.save_page(FakePage("https://x.gov.uk/a", PAGE))
    arc.save_page(FakePage("https://x.gov.uk/big", "z" * 5000))
    arc.record(FakeFinding("https://x.gov.uk/a", "Capital buffers"))
    path = arc.write()

    d = json.loads(path.read_text())
    assert d["summary"]["pages_archived"] == 1
    assert d["summary"]["skipped"]["page-too-large"] == 1
    assert d["summary"]["findings_anchored"] == 1
    assert len(d["pages"]) == 1 and len(d["findings"]) == 1
    assert "without CSS, images or scripts" in d["note"]


def test_the_index_is_json_serialisable_with_awkward_values(tmp_path):
    arc = Archive(tmp_path)
    f = FakeFinding("https://x.gov.uk/a", "T")
    f.published = datetime(2026, 1, 1, tzinfo=timezone.utc)
    arc.record(f)
    json.loads(arc.write().read_text())
