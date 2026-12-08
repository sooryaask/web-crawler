"""Tests for crawler.urls (A3). Pure functions: no I/O, no network, no sleeps."""

from __future__ import annotations

import pytest

from crawler.urls import (
    BINARY_EXTENSIONS,
    host_of,
    in_scope,
    is_probably_binary,
    normalize,
    registrable_domain,
)

BASE = "http://example.com/dir/page.html"


# --------------------------------------------------------------------------
# scheme / emptiness filtering
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "href",
    [
        "mailto:someone@example.com",
        "tel:+15551234567",
        "javascript:void(0)",
        "javascript:alert('hi')",
        "data:text/html;base64,PGh0bWw+",
        "ftp://files.example.com/pub/x.txt",
        "file:///etc/passwd",
        "about:blank",
    ],
)
def test_non_http_schemes_are_dropped(href: str) -> None:
    assert normalize(BASE, href) is None


@pytest.mark.parametrize("href", ["", " ", "   \t  ", "\n", "\r\n", "\t\t"])
def test_empty_or_whitespace_href_is_dropped(href: str) -> None:
    assert normalize(BASE, href) is None


def test_http_and_https_survive() -> None:
    assert normalize(BASE, "http://other.com/x") == "http://other.com/x"
    assert normalize(BASE, "https://other.com/x") == "https://other.com/x"


def test_uppercase_scheme_is_recognized_and_lowercased() -> None:
    assert normalize(BASE, "HTTP://Other.COM/x") == "http://other.com/x"


# --------------------------------------------------------------------------
# fragments and tracking parameters
# --------------------------------------------------------------------------


def test_fragment_is_dropped() -> None:
    assert normalize(BASE, "/a/b#section-3") == "http://example.com/a/b"
    # A bare fragment link points at the page it sits on.
    assert normalize(BASE, "#top") == normalize(BASE, "page.html")


def test_utm_params_normalize_to_the_unparameterized_url() -> None:
    plain = normalize(BASE, "/product")
    assert normalize(BASE, "/product?utm_source=newsletter") == plain
    assert normalize(BASE, "/product?utm_source=x&utm_medium=y&utm_campaign=z") == plain
    assert normalize(BASE, "/product#frag") == plain


@pytest.mark.parametrize(
    "param",
    [
        "utm_source=x",
        "utm_medium=x",
        "utm_campaign=x",
        "utm_term=x",
        "utm_content=x",
        "utm_anything_at_all=x",
        "UTM_SOURCE=x",
        "fbclid=abc",
        "gclid=abc",
        "mc_cid=abc",
        "mc_eid=abc",
        "igshid=abc",
        "ref=twitter",
        "ref_src=twsrc",
    ],
)
def test_every_tracking_param_is_stripped(param: str) -> None:
    assert normalize(BASE, f"/item?{param}") == "http://example.com/item"


def test_tracking_params_are_stripped_but_real_ones_kept() -> None:
    got = normalize(BASE, "/search?utm_source=x&q=shoes&fbclid=y&page=2&ref=z")
    assert got == "http://example.com/search?page=2&q=shoes"


def test_trailing_question_mark_is_stripped() -> None:
    assert normalize(BASE, "/item?") == "http://example.com/item"
    assert normalize(BASE, "/item?utm_source=x") == "http://example.com/item"


# --------------------------------------------------------------------------
# query ordering
# --------------------------------------------------------------------------


def test_query_param_order_does_not_matter() -> None:
    a = normalize(BASE, "/x?b=2&a=1")
    b = normalize(BASE, "/x?a=1&b=2")
    assert a == b == "http://example.com/x?a=1&b=2"


def test_sort_is_stable_for_repeated_keys() -> None:
    # ?x=2&x=1 and ?x=1&x=2 are genuinely different requests, so the relative
    # order of same-key values must survive the sort.
    assert normalize(BASE, "/x?z=9&k=2&k=1") == "http://example.com/x?k=2&k=1&z=9"
    assert normalize(BASE, "/x?z=9&k=1&k=2") == "http://example.com/x?k=1&k=2&z=9"


def test_blank_values_are_preserved() -> None:
    assert normalize(BASE, "/x?a=&b=1") == "http://example.com/x?a=&b=1"


# --------------------------------------------------------------------------
# host, case, ports
# --------------------------------------------------------------------------


def test_host_lowercased_and_path_case_preserved() -> None:
    assert normalize(BASE, "http://EXAMPLE.COM/MixedCase/Path") == "http://example.com/MixedCase/Path"


def test_default_ports_stripped_but_others_kept() -> None:
    assert normalize(BASE, "https://example.com:443/a") == "https://example.com/a"
    assert normalize(BASE, "http://example.com:80/a") == "http://example.com/a"
    assert normalize(BASE, "http://example.com:8080/a") == "http://example.com:8080/a"
    # :80 is NOT a default port for https, so it stays.
    assert normalize(BASE, "https://example.com:80/a") == "https://example.com:80/a"


def test_userinfo_does_not_crash_and_is_dropped() -> None:
    assert normalize(BASE, "http://user:pass@example.com/p") == "http://example.com/p"
    assert normalize(BASE, "http://user@example.com/p") == "http://example.com/p"


def test_idn_host_is_punycoded() -> None:
    assert normalize(BASE, "http://exämple.de/Path") == "http://xn--exmple-cua.de/Path"


def test_scheme_relative_href_inherits_base_scheme() -> None:
    assert normalize("https://example.com/a", "//cdn.example.net/x") == "https://cdn.example.net/x"


def test_missing_host_is_dropped() -> None:
    assert normalize("http:///nohost", "/x") is None


def test_empty_path_becomes_root() -> None:
    assert normalize(BASE, "http://example.com") == "http://example.com/"


# --------------------------------------------------------------------------
# path cleanup
# --------------------------------------------------------------------------


def test_duplicate_slashes_collapse() -> None:
    assert normalize(BASE, "/a//b///c") == "http://example.com/a/b/c"
    assert normalize("http://example.com//x//", "//a///b") == "http://a/b"


def test_dot_segments_resolve() -> None:
    assert normalize("http://example.com/a/b/c", "../../d") == "http://example.com/d"
    assert normalize(BASE, "/a/./b/../c") == "http://example.com/a/c"
    assert normalize(BASE, "/a/b/../") == "http://example.com/a/"


def test_dotdot_above_root_is_clamped_not_escaped() -> None:
    assert normalize("http://example.com/a", "../../../../etc") == "http://example.com/etc"


def test_trailing_slash_is_significant() -> None:
    assert normalize(BASE, "/a") != normalize(BASE, "/a/")


def test_embedded_whitespace_is_encoded_not_dropped() -> None:
    assert normalize(BASE, "/a b") == "http://example.com/a%20b"


def test_existing_escapes_are_not_double_encoded() -> None:
    assert normalize(BASE, "/a%20b") == "http://example.com/a%20b"
    # Escape hex is folded to uppercase, the RFC 3986 canonical spelling.
    assert normalize(BASE, "/a%2fb") == "http://example.com/a%2Fb"


def test_normalize_is_idempotent() -> None:
    hrefs = [
        "/a//b/../c?utm_source=x&b=1&a=2#f",
        "http://USER@Example.com:80/Path/./x/",
        "//other.com/p?ref=q",
        "/a b/c%2Fd?z=1",
    ]
    for href in hrefs:
        once = normalize(BASE, href)
        assert once is not None
        assert normalize(once, once) == once
        assert normalize(BASE, once) == once


# --------------------------------------------------------------------------
# host_of / registrable_domain
# --------------------------------------------------------------------------


def test_host_of() -> None:
    assert host_of("http://User:Pass@Example.COM:8080/a?b=1") == "example.com"
    assert host_of("https://example.com/") == "example.com"
    assert host_of("example.com/x") == "example.com"
    assert host_of("") == ""
    assert host_of("not a url at all") == ""


def test_host_of_ipv6_drops_brackets() -> None:
    assert host_of("http://[::1]:8080/x") == "::1"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://www.example.com/x", "example.com"),
        ("http://a.b.c.example.com/x", "example.com"),
        ("http://example.com/x", "example.com"),
        ("http://news.bbc.co.uk/x", "bbc.co.uk"),
        ("http://shop.example.com.au/x", "example.com.au"),
        ("http://a.b.example.co.jp/x", "example.co.jp"),
        ("http://x.y.gov.uk/", "y.gov.uk"),
        ("http://localhost/x", "localhost"),
        ("http://192.168.0.1/x", "192.168.0.1"),
        ("sub.example.org", "example.org"),
    ],
)
def test_registrable_domain(url: str, expected: str) -> None:
    assert registrable_domain(url) == expected


# --------------------------------------------------------------------------
# in_scope
# --------------------------------------------------------------------------


def test_in_scope_same_host_only() -> None:
    hosts = frozenset({"example.com"})
    assert in_scope("http://example.com/a", allowed_hosts=hosts)
    assert not in_scope("http://other.com/a", allowed_hosts=hosts)
    # A subdomain is a different host under same_host_only.
    assert not in_scope("http://www.example.com/a", allowed_hosts=hosts)


def test_in_scope_seed_host_is_implicitly_allowed() -> None:
    assert in_scope("http://example.com/a", allowed_hosts=frozenset(), seed_host="example.com")
    assert not in_scope("http://other.com/a", allowed_hosts=frozenset(), seed_host="example.com")
    assert in_scope(
        "http://example.com/a", allowed_hosts=frozenset(), seed_host="http://Example.com/seed"
    )


def test_in_scope_cross_subdomain_when_same_host_only_is_false() -> None:
    hosts = frozenset({"example.com"})
    assert in_scope("http://blog.example.com/a", allowed_hosts=hosts, same_host_only=False)
    assert not in_scope("http://example.org/a", allowed_hosts=hosts, same_host_only=False)


def test_in_scope_with_no_constraints_allows_any_http_url() -> None:
    assert in_scope("http://anything.test/a", allowed_hosts=frozenset())


def test_in_scope_rejects_non_http_and_junk() -> None:
    assert not in_scope("mailto:a@b.com", allowed_hosts=frozenset())
    assert not in_scope("ftp://example.com/x", allowed_hosts=frozenset({"example.com"}))
    assert not in_scope("", allowed_hosts=frozenset())


def test_in_scope_allowlist_entries_may_carry_scheme_or_port() -> None:
    hosts = frozenset({"https://Example.com:443", "other.com"})
    assert in_scope("https://example.com/a", allowed_hosts=hosts)
    assert in_scope("http://other.com/a", allowed_hosts=hosts)


# --------------------------------------------------------------------------
# is_probably_binary
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://e.com/doc.pdf",
        "http://e.com/img.JPG",
        "http://e.com/img.jpeg",
        "http://e.com/img.png",
        "http://e.com/anim.gif",
        "http://e.com/bundle.zip",
        "http://e.com/clip.mp4",
        "http://e.com/site.css",
        "http://e.com/app.js",
        "http://e.com/font.woff2",
        "http://e.com/a/b/report.xlsx?download=1",
    ],
)
def test_is_probably_binary_true(url: str) -> None:
    assert is_probably_binary(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://e.com/page.html",
        "http://e.com/page.htm",
        "http://e.com/page.php",
        "http://e.com/articles/",
        "http://e.com/",
        "http://e.com/search?q=file.pdf",
        "http://e.com",
        "",
    ],
)
def test_is_probably_binary_false(url: str) -> None:
    assert not is_probably_binary(url)


def test_binary_extension_table_has_no_dots() -> None:
    assert all("." not in ext and ext == ext.lower() for ext in BINARY_EXTENSIONS)


def test_split_netloc_is_exported_for_other_modules() -> None:
    from crawler.urls import split_netloc

    assert split_netloc("User:Pass@Example.com:8080") == ("example.com", "8080")
    assert split_netloc("example.com") == ("example.com", "")
    assert split_netloc("[::1]:99") == ("[::1]", "99")
