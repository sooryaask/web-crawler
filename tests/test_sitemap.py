"""Tests for crawler.sitemap (A12).

All sitemap bodies come from tests/fixtures/ and `discover` is driven by an
injected fake fetch, so nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import gzip
import pathlib
from datetime import datetime, timezone

import pytest

from crawler.sitemap import (
    SitemapEntry,
    SitemapResult,
    discover,
    parse_lastmod,
    parse_sitemap,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def run(coro):
    """Drive a coroutine without depending on pytest-asyncio config."""
    return asyncio.run(coro)


def fake_fetch(routes: dict[str, str | bytes], log: list[str] | None = None):
    """Build an injected async fetch over a URL -> body mapping."""

    async def fetch(url: str) -> str | bytes:
        if log is not None:
            log.append(url)
        if url not in routes:
            raise FileNotFoundError(url)
        return routes[url]

    return fetch


# --------------------------------------------------------------------------
# Root tag dispatch
# --------------------------------------------------------------------------


def test_sitemapindex_returns_child_sitemaps_and_no_urls() -> None:
    result = parse_sitemap(load("sitemap_index.xml"))

    assert result.kind == "sitemapindex"
    assert result.urls == []
    assert result.sitemaps == [
        "https://example.com/sitemap-news.xml",
        "https://example.com/sitemap-archive.xml",
        "https://example.com/sitemap-pages.xml.gz",
    ]


def test_urlset_returns_entries_and_no_child_sitemaps() -> None:
    result = parse_sitemap(load("sitemap_urlset.xml"))

    assert result.kind == "urlset"
    assert result.sitemaps == []
    # The fourth <url> has no <loc> and is unusable, so it is dropped.
    assert [entry.loc for entry in result.urls] == [
        "https://example.com/a.html",
        "https://example.com/b.html",
        "https://example.com/c.html",
    ]


def test_urlset_carries_changefreq_and_priority() -> None:
    first = parse_sitemap(load("sitemap_urlset.xml")).urls[0]

    assert first.changefreq == "daily"  # normalized from "Daily"
    assert first.priority == 0.8


def test_result_is_a_frozen_dataclass() -> None:
    result = parse_sitemap(load("sitemap_urlset.xml"))

    with pytest.raises(Exception):
        result.kind = "mutated"  # type: ignore[misc]
    with pytest.raises(Exception):
        result.urls[0].loc = "mutated"  # type: ignore[misc]


# --------------------------------------------------------------------------
# Namespaces
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture", "expected_first"),
    [
        ("sitemap_urlset.xml", "https://example.com/a.html"),
        ("sitemap_nonamespace.xml", "https://example.com/no-ns-1.html"),
        ("sitemap_oldnamespace.xml", "https://example.com/old-ns.html"),
    ],
)
def test_namespaces_are_ignored_not_hardcoded(fixture: str, expected_first: str) -> None:
    """Default ns, no ns, and the legacy 0.84 ns must all parse identically."""
    result = parse_sitemap(load(fixture))

    assert result.kind == "urlset"
    assert result.urls[0].loc == expected_first


# --------------------------------------------------------------------------
# lastmod parsing
# --------------------------------------------------------------------------


def test_all_three_lastmod_formats_parse_to_tz_aware_datetimes() -> None:
    entries = parse_sitemap(load("sitemap_urlset.xml")).urls
    by_loc = {entry.loc: entry for entry in entries}

    # Full ISO 8601 with Z
    zulu = by_loc["https://example.com/a.html"].lastmod
    # ISO 8601 with a numeric offset
    offset = by_loc["https://example.com/b.html"].lastmod
    # Bare YYYY-MM-DD
    bare = by_loc["https://example.com/c.html"].lastmod

    for value in (zulu, offset, bare):
        assert isinstance(value, datetime)
        assert value.tzinfo is not None
        assert value.utcoffset() is not None

    assert zulu == datetime(2026, 7, 8, 12, 0, 0, tzinfo=timezone.utc)
    assert offset.utcoffset().total_seconds() == 2 * 3600
    assert bare == datetime(2026, 7, 10, tzinfo=timezone.utc)
    # Aware values can be compared without a TypeError -- the point of anchoring.
    assert zulu < offset < bare


@pytest.mark.parametrize(
    "raw",
    ["not a date at all", "2026-13-45", "", None, "yesterday", "   ", "2026/07/08"],
)
def test_unparseable_lastmod_returns_none_without_raising(raw: str | None) -> None:
    assert parse_lastmod(raw) is None


def test_bad_dates_in_a_document_do_not_lose_the_urls() -> None:
    """A broken date must cost us the date, not the URL."""
    result = parse_sitemap(load("sitemap_baddates.xml"))

    assert len(result.urls) == 4
    assert all(entry.lastmod is None for entry in result.urls)
    # A non-numeric <priority> degrades the same way.
    assert result.urls[3].priority is None


# --------------------------------------------------------------------------
# Extensions
# --------------------------------------------------------------------------


def test_google_news_extension_surfaces_title_and_date() -> None:
    entry = parse_sitemap(load("sitemap_news.xml")).urls[0]

    assert entry.news_title == "Flooding report finds drainage at fault"
    assert entry.news_published == datetime(2026, 8, 9, 8, 15, tzinfo=timezone.utc)
    assert entry.news_publication == "Example Times"
    # lastmod and news:publication_date are distinct signals, both kept.
    assert entry.lastmod == datetime(2026, 8, 9, 10, 0, tzinfo=timezone.utc)
    assert entry.news_published < entry.lastmod


def test_image_and_video_extensions_are_collected() -> None:
    entry = parse_sitemap(load("sitemap_news.xml")).urls[0]

    assert entry.images == (
        "https://example.com/img/flood-1.jpg",
        "https://example.com/img/flood-2.jpg",
    )
    assert entry.videos == ("https://example.com/video/flood.mp4",)


def test_entries_without_extensions_have_empty_defaults() -> None:
    entry = parse_sitemap(load("sitemap_news.xml")).urls[1]

    assert entry.news_title is None
    assert entry.news_published is None
    assert entry.images == ()
    assert entry.videos == ()


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------


def test_gzipped_body_is_decompressed_by_magic_bytes() -> None:
    compressed = gzip.compress(load("sitemap_urlset.xml").encode("utf-8"))

    assert compressed[:2] == b"\x1f\x8b"
    result = parse_sitemap(compressed)

    assert result.kind == "urlset"
    assert len(result.urls) == 3


def test_plain_bytes_body_also_parses() -> None:
    result = parse_sitemap(load("sitemap_urlset.xml").encode("utf-8"))

    assert len(result.urls) == 3


@pytest.mark.parametrize(
    "junk",
    ["", "   ", "<urlset><url><loc>unclosed", "not xml at all", "<html><body>404</body></html>"],
)
def test_malformed_documents_yield_empty_results_without_raising(junk: str) -> None:
    result = parse_sitemap(junk)

    assert isinstance(result, SitemapResult)
    assert result.urls == []
    assert result.sitemaps == []


# --------------------------------------------------------------------------
# discover()
# --------------------------------------------------------------------------


def test_discover_follows_one_level_of_nesting() -> None:
    routes = {
        "https://example.com/sitemap.xml": load("sitemap_index.xml"),
        "https://example.com/sitemap-news.xml": load("sitemap_news.xml"),
        "https://example.com/sitemap-archive.xml": load("sitemap_urlset.xml"),
        "https://example.com/sitemap-pages.xml.gz": gzip.compress(
            load("sitemap_nonamespace.xml").encode("utf-8")
        ),
    }
    log: list[str] = []

    entries = run(discover(fake_fetch(routes, log), ["https://example.com/sitemap.xml"]))

    assert len(log) == 4  # the index plus its three children
    # 2 news + 3 urlset + 2 gzipped = 7 URLs, discovered in one walk
    assert len(entries) == 7
    locs = {entry.loc for entry in entries}
    assert "https://example.com/news/flooding-report.html" in locs
    assert "https://example.com/a.html" in locs
    assert "https://example.com/no-ns-1.html" in locs
    assert all(isinstance(entry, SitemapEntry) for entry in entries)


def test_discover_respects_max_sitemaps() -> None:
    routes = {
        "https://example.com/sitemap.xml": load("sitemap_index.xml"),
        "https://example.com/sitemap-news.xml": load("sitemap_news.xml"),
        "https://example.com/sitemap-archive.xml": load("sitemap_urlset.xml"),
        "https://example.com/sitemap-pages.xml.gz": load("sitemap_nonamespace.xml"),
    }
    log: list[str] = []

    entries = run(
        discover(
            fake_fetch(routes, log),
            ["https://example.com/sitemap.xml"],
            max_sitemaps=2,
        )
    )

    assert len(log) == 2  # the budget is on fetches, and it is enforced
    assert len(entries) == 2  # only sitemap-news.xml was read


def test_discover_respects_max_depth() -> None:
    routes = {
        "https://example.com/d0.xml": (
            '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://example.com/d1.xml</loc></sitemap></sitemapindex>"
        ),
        "https://example.com/d1.xml": (
            '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://example.com/d2.xml</loc></sitemap></sitemapindex>"
        ),
        "https://example.com/d2.xml": load("sitemap_urlset.xml"),
    }

    shallow_log: list[str] = []
    shallow = run(
        discover(
            fake_fetch(routes, shallow_log), ["https://example.com/d0.xml"], max_depth=1
        )
    )
    assert shallow_log == ["https://example.com/d0.xml", "https://example.com/d1.xml"]
    assert shallow == []  # d2.xml sits past the cap, so its URLs are never seen

    deep_log: list[str] = []
    deep = run(
        discover(fake_fetch(routes, deep_log), ["https://example.com/d0.xml"], max_depth=2)
    )
    assert len(deep_log) == 3
    assert len(deep) == 3


def test_discover_terminates_on_a_self_referencing_cycle() -> None:
    """An index that lists itself is a real misconfiguration, not a hypothetical."""
    routes = {
        "https://example.com/sitemap-cycle.xml": load("sitemap_cycle.xml"),
        "https://example.com/sitemap-cycle-b.xml": load("sitemap_cycle_b.xml"),
    }
    log: list[str] = []

    entries = run(
        discover(fake_fetch(routes, log), ["https://example.com/sitemap-cycle.xml"])
    )

    # Each sitemap fetched exactly once despite pointing back at each other.
    assert sorted(log) == [
        "https://example.com/sitemap-cycle-b.xml",
        "https://example.com/sitemap-cycle.xml",
    ]
    assert entries == []


def test_discover_prunes_a_failing_child_and_keeps_going() -> None:
    routes = {
        "https://example.com/sitemap.xml": load("sitemap_index.xml"),
        # sitemap-news.xml is deliberately absent -> fetch raises
        "https://example.com/sitemap-archive.xml": load("sitemap_urlset.xml"),
        "https://example.com/sitemap-pages.xml.gz": load("sitemap_nonamespace.xml"),
    }

    entries = run(discover(fake_fetch(routes), ["https://example.com/sitemap.xml"]))

    assert len(entries) == 5  # 3 + 2; the dead branch cost nothing else
    assert "https://example.com/news/flooding-report.html" not in {
        entry.loc for entry in entries
    }


def test_discover_dedupes_urls_seen_through_two_parents() -> None:
    routes = {
        "https://example.com/root.xml": (
            '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            "<sitemap><loc>https://example.com/one.xml</loc></sitemap>"
            "<sitemap><loc>https://example.com/two.xml</loc></sitemap></sitemapindex>"
        ),
        "https://example.com/one.xml": load("sitemap_urlset.xml"),
        "https://example.com/two.xml": load("sitemap_urlset.xml"),
    }

    entries = run(discover(fake_fetch(routes), ["https://example.com/root.xml"]))

    assert len(entries) == 3  # not 6


def test_discover_with_no_roots_returns_empty() -> None:
    assert run(discover(fake_fetch({}), [])) == []


# --------------------------------------------------------------------------
# The real captured sitemap
# --------------------------------------------------------------------------


def test_real_apple_sitemap_parses_to_a_non_empty_urlset() -> None:
    result = parse_sitemap(load("apple_sitemap.xml"))

    assert result.kind == "urlset"
    assert result.sitemaps == []
    assert len(result.urls) > 100
    assert all(entry.loc.startswith("https://www.apple.com/newsroom/") for entry in result.urls)


def test_real_apple_sitemap_surfaces_video_extensions() -> None:
    """Apple's newsroom sitemap carries video:video but no <lastmod> at all.

    Worth asserting: it shows the parser must not depend on lastmod being
    present, and that freshness sometimes has to come from the extensions.
    """
    result = parse_sitemap(load("apple_sitemap.xml"))

    assert any(entry.videos for entry in result.urls)
    assert all(entry.lastmod is None for entry in result.urls)


def test_real_apple_sitemap_drives_discover() -> None:
    routes = {"https://www.apple.com/newsroom/sitemap.xml": load("apple_sitemap.xml")}

    entries = run(
        discover(fake_fetch(routes), ["https://www.apple.com/newsroom/sitemap.xml"])
    )

    assert len(entries) > 100
