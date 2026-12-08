"""Enqueue-priority banding.

A regression suite for a bug a Tier 2 reviewer caught on a live run: with every
discovered link sharing one band, a 12-page crawl of books.toscrape.com spent
its whole budget on a 50-link category sidebar and never fetched a single
product page. Extraction was fine; the crawl never saw a detail page.
"""

from __future__ import annotations

import pytest

from crawler.crawl import url_priority

DETAIL = 0
UNKNOWN = 1
LISTING = 2


@pytest.mark.parametrize("url", [
    "https://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html",
    "https://www.apple.com/newsroom/2026/12/apple-announces-new-silicon/",
    "https://www.ft.com/content/abc-123-def-456",
    "https://x.com/2026/03/a-story",
    "https://x.com/article/some-long-story-slug",
    "https://x.com/p/another-multi-word-slug",
])
def test_leaf_content_gets_the_top_band(url):
    assert url_priority(url) == DETAIL


@pytest.mark.parametrize("url", [
    "https://books.toscrape.com/catalogue/category/books/mystery_3/index.html",
    "https://books.toscrape.com/catalogue/category/books_1/index.html",
    "https://books.toscrape.com/catalogue/page-2.html",
    "https://x.com/category/science-fiction-and-fantasy/",
    "https://x.com/tag/apple/",
    "https://x.com/author/jane/",
    "https://x.com/news?page=4",
    "https://x.com/archive/",
])
def test_navigation_is_demoted(url):
    assert url_priority(url) == LISTING


@pytest.mark.parametrize("url", [
    "https://books.toscrape.com/index.html",
    "https://www.ft.com/markets",
    "https://x.com/about",
    "https://x.com/",
])
def test_unclassified_sits_between(url):
    assert url_priority(url) == UNKNOWN


def test_index_html_does_not_demote_a_detail_page():
    """`index.html` is a default FILENAME, not a listing marker. Treating it as
    one demoted every detail page on sites that serve /slug/index.html -- which
    is precisely how the books.toscrape product pages got buried."""
    detail = "https://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"
    assert url_priority(detail) == DETAIL
    assert url_priority("https://books.toscrape.com/index.html") != LISTING


def test_a_multi_word_category_slug_is_still_a_listing():
    """The ordering hazard: a category whose slug has several hyphenated words
    also matches the detail shape. The listing signal must win."""
    assert url_priority("https://x.com/category/science-fiction-and-fantasy/") == LISTING
    assert url_priority("https://x.com/tag/machine-learning-and-ai/") == LISTING


def test_listings_are_demoted_not_excluded():
    """Listings are how detail pages get discovered, so they must stay in a
    real band rather than be dropped."""
    assert url_priority("https://x.com/category/books/") == LISTING
    assert LISTING < 99
