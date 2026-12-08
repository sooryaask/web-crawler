"""Tests for crawler.parser (A8).

Every test reads from tests/fixtures/ -- the live captures were taken once and
committed, so the suite is deterministic and runs offline.
"""

from __future__ import annotations

import pathlib
from datetime import datetime, timezone

import pytest
from selectolax.lexbor import LexborHTMLParser

from crawler.contracts import Extractor, Page
from crawler.parser import (
    HtmlExtractor,
    _strip_site_suffix,
    extract_text,
    find_embedded_state,
    score_block,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

APPLE_ARTICLE_URL = (
    "https://www.apple.com/newsroom/2026/12/"
    "apple-reveals-the-winners-of-the-2026-app-store-awards/"
)


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def page(name: str, url: str = "https://example.com/story/", final_url: str | None = None) -> Page:
    """Build a Page around a fixture file."""
    return Page(
        url=url,
        final_url=final_url if final_url is not None else url,
        status=200,
        text=load(name),
        headers={"content-type": "text/html"},
        fetched_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        elapsed_ms=12,
        content_type="text/html",
    )


@pytest.fixture
def extractor() -> HtmlExtractor:
    return HtmlExtractor()


# --------------------------------------------------------------------------
# Protocol conformance
# --------------------------------------------------------------------------


def test_conforms_to_extractor_protocol(extractor: HtmlExtractor) -> None:
    assert isinstance(extractor, Extractor)


# --------------------------------------------------------------------------
# JSON-LD: the real Apple article
# --------------------------------------------------------------------------


def test_real_apple_article_actually_ships_jsonld() -> None:
    """Documents the premise of strategy #1 on a real news site."""
    tags = LexborHTMLParser(load("apple_article.html")).css(
        'script[type="application/ld+json"]'
    )
    assert len(tags) >= 1


def test_apple_article_jsonld_wins_and_yields_headline(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("apple_article.html", url=APPLE_ARTICLE_URL))

    assert record.source == "json-ld"
    assert record.fields["headline"]
    assert record.fields["headline"].startswith("Apple reveals the winners")


def test_apple_article_published_is_parseable_and_tz_aware(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("apple_article.html", url=APPLE_ARTICLE_URL))

    published = datetime.fromisoformat(record.fields["published"])
    assert published.tzinfo is not None
    assert published.year == 2026

    modified = datetime.fromisoformat(record.fields["modified"])
    assert modified.tzinfo is not None


def test_apple_article_fills_meta_fields_too(extractor: HtmlExtractor) -> None:
    """JSON-LD wins, but meta still backfills what it did not supply."""
    record = extractor.extract(page("apple_article.html", url=APPLE_ARTICLE_URL))

    assert record.fields["canonical"].startswith("https://www.apple.com/newsroom/")
    assert record.fields["description"]
    assert record.fields["image"].startswith("https://")


# --------------------------------------------------------------------------
# JSON-LD: the three payload shapes
# --------------------------------------------------------------------------


def test_jsonld_bare_object_form(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("jsonld_bare.html"))

    assert record.source == "json-ld"
    assert record.fields["headline"] == "Bare object JSON-LD works"
    assert record.fields["author"] == "Ada Lovelace"
    assert record.fields["body"].startswith("The body text lives in articleBody")
    assert record.fields["image"] == "https://example.com/img/bare.jpg"
    assert datetime.fromisoformat(record.fields["published"]).tzinfo is not None
    assert datetime.fromisoformat(record.fields["modified"]).tzinfo is not None


def test_jsonld_array_form_picks_article_over_webpage(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("jsonld_array.html"))

    assert record.source == "json-ld"
    assert record.fields["headline"] == "Array JSON-LD works"
    # A list of authors (mixed objects and strings) is joined.
    assert record.fields["author"] == "Grace Hopper, Alan Turing"
    # image given as a list of ImageObject
    assert record.fields["image"] == "https://example.com/img/array.jpg"
    # bare YYYY-MM-DD is anchored to UTC
    assert datetime.fromisoformat(record.fields["published"]).tzinfo is not None


def test_jsonld_graph_form(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("jsonld_graph.html"))

    assert record.source == "json-ld"
    assert record.fields["headline"] == "Graph JSON-LD works"
    assert record.fields["author"] == "Katherine Johnson"
    assert record.fields["image"] == "https://example.com/img/graph.jpg"


def test_malformed_jsonld_tag_does_not_block_a_valid_one(extractor: HtmlExtractor) -> None:
    """Two broken payloads precede the good one; parsing must be per-tag."""
    record = extractor.extract(page("jsonld_malformed.html"))

    assert record.source == "json-ld"
    assert record.fields["headline"] == "Survivor headline from the valid tag"
    assert record.fields["author"] == "Margaret Hamilton"


# --------------------------------------------------------------------------
# links()
# --------------------------------------------------------------------------


def test_links_resolve_against_final_url_not_url(extractor: HtmlExtractor) -> None:
    """The post-redirect URL is the resolution base. Using `url` 404s."""
    links = extractor.links(
        page(
            "links_relative.html",
            url="https://old.example.com/wrong/place/",
            final_url="https://new.example.org/right/place/",
        )
    )

    assert "https://new.example.org/right/place/article.html" in links
    assert "https://old.example.com/wrong/place/article.html" not in links
    assert not any(link.startswith("https://old.example.com") for link in links)
    # root-relative hrefs take the final_url's host too
    assert "https://new.example.org/absolute/path.html" in links


def test_base_href_overrides_the_resolution_base(extractor: HtmlExtractor) -> None:
    links = extractor.links(
        page(
            "links_base.html",
            url="https://example.com/deep/path/",
            final_url="https://example.com/deep/path/",
        )
    )

    assert links == [
        "https://example.com/base-dir/from-base.html",
        "https://example.com/base-dir/deeper/two.html",
    ]


def test_nofollow_links_are_skipped(extractor: HtmlExtractor) -> None:
    links = extractor.links(page("links_relative.html", url="https://example.com/a/b/"))

    assert not any("spam.html" in link for link in links)
    assert not any("ugc.html" in link for link in links)


def test_meta_robots_nofollow_yields_no_links(extractor: HtmlExtractor) -> None:
    assert extractor.links(page("links_norobots.html", url="https://example.com/")) == []


def test_links_dedupe_preserving_order_and_drop_non_links(extractor: HtmlExtractor) -> None:
    links = extractor.links(page("links_relative.html", url="https://example.com/a/b/"))

    assert links == [
        "https://example.com/a/b/article.html",
        "https://example.com/absolute/path.html",
        "https://other.example/full",
    ]
    # fragments, javascript:, mailto: and <template> phantoms are all gone
    assert not any("phantom" in link or "mailto" in link for link in links)


def test_links_are_absolute_but_not_normalized(extractor: HtmlExtractor) -> None:
    """Normalization belongs to urls.py; we must not pre-empt it."""
    links = extractor.links(page("books_index.html", url="https://books.toscrape.com/"))

    assert links
    assert all(link.startswith(("http://", "https://")) for link in links)
    # urljoin leaves index.html, ../ remnants and case alone -- proof we did
    # not normalize: a normalizer would have collapsed these.
    assert any(link.endswith("index.html") for link in links)


# --------------------------------------------------------------------------
# DOM scoring and link density
# --------------------------------------------------------------------------


def test_link_density_penalty_prose_beats_nav(extractor: HtmlExtractor) -> None:
    """Density, not length, decides. The nav is the LONGER block here.

    Raw text length alone would pick the navigation column. The link-density
    penalty is the only thing that reverses that, which is exactly the claim
    the scorer's docstring makes.
    """
    tree = LexborHTMLParser(load("link_density.html"))
    nav = tree.css_first("div.sidebar-nav")
    prose = tree.css_first("p.story-text")

    # The nav genuinely wins on the naive feature...
    assert len(extract_text(nav)) > len(extract_text(prose))
    # ...and still loses by orders of magnitude once density is applied.
    assert score_block(nav) < score_block(prose) / 100
    assert score_block(nav) < 0.01
    assert score_block(prose) > 1.0


def test_link_density_chooses_prose_as_the_body(extractor: HtmlExtractor) -> None:
    record = extractor.extract(page("link_density.html", url="https://example.com/story/"))

    assert record.source == "dom"
    body = record.fields["body"]
    assert body.startswith("The committee published its findings")
    assert "Classified Advertising" not in body
    assert "Crosswords" not in body


def test_headline_falls_back_to_title_with_site_suffix_stripped(
    extractor: HtmlExtractor,
) -> None:
    record = extractor.extract(page("title_suffix.html", url="https://example.com/q/"))

    assert record.fields["headline"] == "Quarterly results beat expectations"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Title | Apple", "Title"),
        ("Title - Apple", "Title"),
        ("Title – Apple Newsroom", "Title"),
        ("Title — Example Times", "Title"),
        # A long trailing segment is part of the headline, not a site name.
        (
            "Fixed - a very long trailing clause that is clearly not a site name at all",
            "Fixed - a very long trailing clause that is clearly not a site name at all",
        ),
        ("No separator here", "No separator here"),
    ],
)
def test_site_suffix_stripping_cases(raw: str, expected: str) -> None:
    assert _strip_site_suffix(raw) == expected


def test_real_apple_title_suffix_is_strippable() -> None:
    """The real fixture's <title> ends in ' - Apple'."""
    title = LexborHTMLParser(load("apple_article.html")).css_first("title").text()

    assert " - Apple" in title
    assert _strip_site_suffix(title).endswith("App Store Awards".replace(" ", " "))


def test_js_rendered_page_yields_almost_no_body(extractor: HtmlExtractor) -> None:
    """quotes.toscrape.com/js keeps its content in a JS array, not the DOM.

    This is the negative case that proves DOM scoring cannot invent content:
    the quotes are genuinely absent from the served markup.
    """
    record = extractor.extract(page("quotes_js.html", url="https://quotes.toscrape.com/js/"))

    body = record.fields.get("body") or ""
    assert len(body) < 200
    # The actual payload sits in a <script>, so it must not leak into text.
    assert "Albert Einstein" not in body
    assert "world as we have created it" not in body


def test_js_rendered_page_content_is_in_the_source_but_not_the_dom() -> None:
    """Confirms the fixture is a real JS-rendered negative, not just empty."""
    html = load("quotes_js.html")

    assert "Albert Einstein" in html  # it IS in the bytes
    assert "Albert Einstein" not in extract_text(html)  # but not in the DOM text


# --------------------------------------------------------------------------
# extract_text
# --------------------------------------------------------------------------


def test_extract_text_strips_noise_and_collapses_whitespace() -> None:
    html = """
    <html><body>
      <script>var x = "script text";</script>
      <style>.a { color: red; }</style>
      <noscript>noscript text</noscript>
      <template><p>template text</p></template>
      <p>Real   visible\n\ntext</p>
    </body></html>
    """
    text = extract_text(html)

    assert text == "Real visible text"
    for leaked in ("script text", "color: red", "noscript text", "template text"):
        assert leaked not in text


def test_extract_text_accepts_a_node_without_mutating_the_tree() -> None:
    tree = LexborHTMLParser("<div id='d'><script>junk()</script><p>Kept</p></div>")
    node = tree.css_first("div#d")

    assert extract_text(node) == "Kept"
    # The caller's tree still has its <script> -- extraction is non-destructive.
    assert tree.css_first("script") is not None


# --------------------------------------------------------------------------
# find_embedded_state
# --------------------------------------------------------------------------


def test_find_embedded_state_reads_next_data() -> None:
    state = find_embedded_state(page("next_data.html"))

    assert isinstance(state, dict)
    assert state["props"]["pageProps"]["article"]["headline"] == "From embedded state"


def test_find_embedded_state_reads_a_js_global_with_braces_in_strings() -> None:
    """Brace counting must respect string literals or the slice ends early."""
    state = find_embedded_state(page("initial_state.html"))

    assert isinstance(state, dict)
    assert state["ok"] is True
    assert state["feed"][0]["title"] == "Item with a } brace in it"


def test_find_embedded_state_returns_none_for_server_rendered_html() -> None:
    """No embedded state -> the page is genuinely server-rendered HTML."""
    assert find_embedded_state(page("books_index.html")) is None


def test_find_embedded_state_on_the_real_apple_article() -> None:
    """The answer to 'do I need Playwright?' for apple.com is: no."""
    state = find_embedded_state(page("apple_article.html", url=APPLE_ARTICLE_URL))

    assert isinstance(state, dict) and state


# --------------------------------------------------------------------------
# Record bookkeeping
# --------------------------------------------------------------------------


def test_record_metadata_host_from_final_url_and_flags_left_empty(
    extractor: HtmlExtractor,
) -> None:
    record = extractor.extract(
        page(
            "jsonld_bare.html",
            url="https://old.example.com/x",
            final_url="https://new.example.org/y",
        )
    )

    assert record.url == "https://old.example.com/x"
    assert record.host == "new.example.org"
    assert record.fields["final_url"] == "https://new.example.org/y"
    # Validation is a different module: we must not pre-flag anything.
    assert record.flags == []
    assert record.clean is True
    assert record.extracted_at is not None and record.extracted_at.tzinfo is not None


def test_meta_only_page_reports_meta_as_source(extractor: HtmlExtractor) -> None:
    """The Apple newsroom index has OG tags but no article JSON-LD."""
    record = extractor.extract(
        page("apple_newsroom.html", url="https://www.apple.com/newsroom/")
    )

    assert record.source == "meta"
    assert record.fields["headline"]
    assert record.fields["canonical"] == "https://www.apple.com/newsroom/"


def test_empty_page_text_is_handled(extractor: HtmlExtractor) -> None:
    empty = Page(
        url="https://example.com/",
        final_url="https://example.com/",
        status=204,
        text="",
        headers={},
        fetched_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
        elapsed_ms=1,
    )

    record = extractor.extract(empty)

    assert record.fields == {}
    assert record.flags == []
    assert extractor.links(empty) == []
