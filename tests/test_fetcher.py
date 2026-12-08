"""Tests for crawler.fetcher. Local fixture server only -- no external network.

The suite is deliberately fast: the only test that waits on wall-clock time is
the Retry-After one (it must prove we actually slept), and the timeout test
uses a 0.5s client timeout against a 3s route rather than the 20s default.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
import pytest

from crawler.contracts import USER_AGENT, CrawlConfig, FetchError, Page
from crawler.fetcher import (
    DnsCache,
    HttpFetcher,
    decode_body,
    looks_binary,
    meta_charset,
    parse_retry_after,
)
from tests.fixture_site import (
    BIG_BYTES,
    LYING_TYPE_MAGIC,
    META_CHARSET_TEXT,
    MOJIBAKE_TEXT,
    SOFT_404_MARKER,
    FixtureSite,
    fixture_site,  # noqa: F401  -- re-exported so pytest can find the fixture
)

BIG_CAP = 500_000
"""Body cap used for the /big tests. Not a multiple of the 64 KiB read chunk, so
the abort lands strictly below the cap rather than exactly on it."""


def make_config(**overrides: Any) -> CrawlConfig:
    """A config tuned for tests: short timeout, no retries unless asked."""
    base: dict[str, Any] = {
        "timeout": 2.0,
        "max_retries": 0,
        "max_body_bytes": BIG_CAP,
        "max_redirects": 5,
    }
    base.update(overrides)
    return CrawlConfig(**base)


@asynccontextmanager
async def make_fetcher(config: CrawlConfig | None = None, **kwargs: Any) -> AsyncIterator[HttpFetcher]:
    fetcher = HttpFetcher(config or make_config(), backoff_base=0.01, backoff_cap=0.05, **kwargs)
    try:
        yield fetcher
    finally:
        await fetcher.aclose()


# --------------------------------------------------------------------------
# happy path
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_200_returns_page_with_text(fixture_site: FixtureSite) -> None:
    url = fixture_site.url("/page/1")
    async with make_fetcher() as fetcher:
        result = await fetcher.get(url, depth=2)

    assert isinstance(result, Page)
    assert result.status == 200
    assert result.ok and result.is_html
    assert "<h1>Page 1</h1>" in result.text
    assert "application/ld+json" in result.text
    assert result.content_type == "text/html"
    assert result.depth == 2
    assert result.elapsed_ms >= 0
    assert result.fetched_at.tzinfo is not None


@pytest.mark.asyncio
async def test_no_redirect_means_empty_chain_and_identical_final_url(
    fixture_site: FixtureSite,
) -> None:
    url = fixture_site.url("/page/1")
    async with make_fetcher() as fetcher:
        page = await fetcher.get(url)

    assert isinstance(page, Page)
    assert page.redirect_chain == ()
    assert page.final_url == url


@pytest.mark.asyncio
async def test_user_agent_is_sent_on_every_request(fixture_site: FixtureSite) -> None:
    async with make_fetcher() as fetcher:
        page = await fetcher.get(fixture_site.url("/echo-headers"))

    assert isinstance(page, Page)
    assert USER_AGENT in page.text
    assert page.content_type == "application/json"


# --------------------------------------------------------------------------
# error pages are pages, not errors
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "status"), [("/gone", 404), ("/boom", 500)])
async def test_http_error_status_is_a_page_not_a_fetcherror(
    fixture_site: FixtureSite, path: str, status: int
) -> None:
    """A 404/500 is a *successful* fetch of an error page.

    Collapsing it into FetchError loses the information that the server answered
    us, and makes it impossible to apply the right retry policy to each.
    """
    async with make_fetcher() as fetcher:
        result = await fetcher.get(fixture_site.url(path))

    assert isinstance(result, Page), f"{path} should be a Page, got {result!r}"
    assert result.status == status
    assert not result.ok


@pytest.mark.asyncio
async def test_404_is_never_retried(fixture_site: FixtureSite) -> None:
    """Retrying a 404 cannot change the answer; it only wastes requests."""
    async with make_fetcher(make_config(max_retries=3)) as fetcher:
        result = await fetcher.get(fixture_site.url("/gone"))
        stats = fetcher.stats()

    assert isinstance(result, Page) and result.status == 404
    assert stats["requests"] == 1
    assert stats["retries"] == 0


@pytest.mark.asyncio
async def test_soft_404_is_returned_as_200(fixture_site: FixtureSite) -> None:
    """The fetcher must not try to be clever: the trap is a content-level
    problem, and detecting it belongs to the trap/validation tier."""
    async with make_fetcher() as fetcher:
        page = await fetcher.get(fixture_site.url("/soft-404"))

    assert isinstance(page, Page)
    assert page.status == 200
    assert SOFT_404_MARKER in page.text


# --------------------------------------------------------------------------
# timeouts
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_slow_route_times_out_quickly(fixture_site: FixtureSite) -> None:
    config = make_config(timeout=0.5, max_retries=0)
    started = time.monotonic()
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/slow"))
        stats = fetcher.stats()
    elapsed = time.monotonic() - started

    assert isinstance(result, FetchError)
    assert result.kind == "timeout", result.detail
    assert result.attempts == 1
    assert elapsed < 2.0, "the client timeout, not the server, should end this"
    assert stats["errors"] == {"timeout": 1}


@pytest.mark.asyncio
async def test_timeout_is_retried_up_to_max_retries(fixture_site: FixtureSite) -> None:
    config = make_config(timeout=0.3, max_retries=2)
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/slow"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError) and result.kind == "timeout"
    assert result.attempts == 3, "max_retries=2 means 3 attempts total"
    assert stats["requests"] == 3
    assert stats["retries"] == 2


# --------------------------------------------------------------------------
# size guard
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_big_body_aborts_mid_stream(fixture_site: FixtureSite) -> None:
    """The headline size-guard test.

    /big sends ~12 MB with *no* Content-Length, so only the streaming check can
    stop it. We assert on bytes actually transferred, because "returned
    too_large" is also what a fetcher that buffered all 12 MB and then measured
    it would report -- and that fetcher would die on a 2 GB response.
    """
    fixture_site.reset()
    config = make_config(max_body_bytes=BIG_CAP)
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/big"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError)
    assert result.kind == "too_large", result
    assert "max_body_bytes" in result.detail

    buffered = stats["bytes"]
    from_wire = stats["wire_bytes"]
    print(f"/big: buffered={buffered} wire={from_wire} cap={BIG_CAP} served_size={BIG_BYTES}")

    assert 0 < buffered < config.max_body_bytes, (
        f"buffered {buffered} bytes; must stay under the {config.max_body_bytes}-byte cap"
    )
    assert from_wire < BIG_BYTES / 4, (
        f"pulled {from_wire} bytes off the wire out of {BIG_BYTES}: the stream did not abort early"
    )

    # Server side: it never got to push the whole document either.
    deadline = time.monotonic() + 3.0
    while fixture_site.bytes_written("/big") == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    written = fixture_site.bytes_written("/big")
    assert 0 < written < BIG_BYTES, f"server wrote {written} of {BIG_BYTES} bytes"


@pytest.mark.asyncio
async def test_declared_content_length_is_rejected_without_downloading(
    fixture_site: FixtureSite,
) -> None:
    """Fast path: an honest oversized Content-Length costs us zero body bytes."""
    config = make_config(max_body_bytes=BIG_CAP)
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/big-declared"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError) and result.kind == "too_large"
    assert "Content-Length" in result.detail
    assert stats["bytes"] == 0, "the body must never be read when the header already fails"
    assert stats["bytes"] < config.max_body_bytes


@pytest.mark.asyncio
async def test_too_large_is_not_retried(fixture_site: FixtureSite) -> None:
    config = make_config(max_body_bytes=BIG_CAP, max_retries=3)
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/big-declared"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError) and result.kind == "too_large"
    assert stats["requests"] == 1, "a too-large body will be too large next time too"


# --------------------------------------------------------------------------
# content-type guard
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lying_content_type_is_rejected(fixture_site: FixtureSite) -> None:
    """/lying-type declares text/html and serves a PNG.

    Trusting the header puts binary garbage into the extraction pipeline, so the
    body is sniffed as well.
    """
    async with make_fetcher() as fetcher:
        result = await fetcher.get(fixture_site.url("/lying-type"))

    assert isinstance(result, FetchError), f"expected rejection, got {result!r}"
    assert result.kind == "bad_type", result.detail


@pytest.mark.asyncio
async def test_disallowed_content_type_is_rejected_from_headers(
    fixture_site: FixtureSite,
) -> None:
    """A type outside the allowlist is refused on HEADERS alone, before the
    body is transferred -- hence the bytes == 0 assertion.

    The config is narrowed explicitly here. text/plain used to be absent from
    the DEFAULT allowlist, which made this test pass for the wrong reason and
    also silently broke sitemap-driven discovery: robots.txt and sitemap.xml
    were rejected before their bodies were read. The default now admits the
    XML/text types (see test_default_allowlist_permits_robots_and_sitemaps),
    so exercising the guard requires narrowing it on purpose.
    """
    config = make_config(allowed_content_types=("text/html",))
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/robots.txt"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError) and result.kind == "bad_type"
    assert "text/plain" in result.detail
    assert stats["bytes"] == 0


@pytest.mark.asyncio
async def test_default_allowlist_permits_robots_and_sitemaps(
    fixture_site: FixtureSite,
) -> None:
    """Regression guard for A12.

    With text/plain and application/xml missing from the default allowlist, the
    content-type guard rejected robots.txt and sitemap.xml before reading them,
    which disables sitemap-driven discovery entirely while looking like an
    empty sitemap rather than an error.
    """
    async with make_fetcher() as fetcher:
        robots = await fetcher.get(fixture_site.url("/robots.txt"))
        sitemap = await fetcher.get(fixture_site.url("/sitemap.xml"))

    assert not isinstance(robots, FetchError), f"robots.txt rejected: {robots}"
    assert "User-agent" in robots.text
    assert not isinstance(sitemap, FetchError), f"sitemap.xml rejected: {sitemap}"
    assert "<urlset" in sitemap.text or "<sitemapindex" in sitemap.text


@pytest.mark.asyncio
async def test_allowed_content_types_can_be_widened(fixture_site: FixtureSite) -> None:
    config = make_config(
        allowed_content_types=("text/html", "text/plain", "application/xml")
    )
    async with make_fetcher(config) as fetcher:
        robots = await fetcher.get(fixture_site.url("/robots.txt"))
        sitemap = await fetcher.get(fixture_site.url("/sitemap.xml"))

    assert isinstance(robots, Page) and "Disallow: /private/" in robots.text
    assert isinstance(sitemap, Page) and "<urlset" in sitemap.text


# --------------------------------------------------------------------------
# redirects
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_redirect_chain_is_recorded(fixture_site: FixtureSite) -> None:
    url = fixture_site.url("/redirect-chain/3")
    async with make_fetcher() as fetcher:
        page = await fetcher.get(url)

    assert isinstance(page, Page), page
    assert page.status == 200
    assert page.final_url == fixture_site.url("/redirect-chain/0")
    assert page.redirect_chain == (
        fixture_site.url("/redirect-chain/2"),
        fixture_site.url("/redirect-chain/1"),
        fixture_site.url("/redirect-chain/0"),
    )
    assert page.url == url, "Page.url stays the URL we asked for"


@pytest.mark.asyncio
async def test_redirect_chain_beyond_max_redirects_errors(fixture_site: FixtureSite) -> None:
    config = make_config(max_redirects=5)
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(fixture_site.url("/redirect-chain/10"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError), result
    assert result.kind == "too_many_redirects", result.detail
    assert stats["requests"] == 6, "5 redirects followed, then we stop"


@pytest.mark.asyncio
async def test_redirect_loop_is_detected(fixture_site: FixtureSite) -> None:
    """a -> b -> a. Detected by the repeat, not by exhausting max_redirects, so
    a tight cycle is caught in two hops instead of five."""
    async with make_fetcher(make_config(max_redirects=20)) as fetcher:
        result = await fetcher.get(fixture_site.url("/redirect-loop/a"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError), result
    assert result.kind == "redirect_loop", result.detail
    assert stats["requests"] == 2, "no need to walk the cycle 20 times"


@pytest.mark.asyncio
async def test_redirect_loop_is_not_retried(fixture_site: FixtureSite) -> None:
    async with make_fetcher(make_config(max_retries=3)) as fetcher:
        result = await fetcher.get(fixture_site.url("/redirect-loop/a"))
        stats = fetcher.stats()

    assert isinstance(result, FetchError) and result.kind == "redirect_loop"
    assert stats["requests"] == 2


# --------------------------------------------------------------------------
# retries and Retry-After
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_429_is_retried_and_retry_after_is_honoured(fixture_site: FixtureSite) -> None:
    """Retry-After: 1 means wait a second, not 10 ms of exponential backoff.

    Ignoring the header is both rude and counter-productive: the server told us
    exactly when it would serve us again.
    """
    url = fixture_site.url("/429?key=honour")
    config = make_config(max_retries=2)
    started = time.monotonic()
    async with make_fetcher(config) as fetcher:
        result = await fetcher.get(url)
        stats = fetcher.stats()
    elapsed = time.monotonic() - started

    assert isinstance(result, Page), result
    assert result.status == 200
    assert "Recovered" in result.text
    assert elapsed >= 1.0, f"Retry-After: 1 was ignored (took {elapsed:.3f}s)"
    assert stats["retries"] == 1
    assert stats["status"] == {200: 1, 429: 1}


@pytest.mark.asyncio
async def test_429_with_http_date_retry_after(fixture_site: FixtureSite) -> None:
    """The HTTP-date form of Retry-After must work too -- plenty of servers use it."""
    url = fixture_site.url("/429-date?key=date")
    async with make_fetcher(make_config(max_retries=2)) as fetcher:
        result = await fetcher.get(url)
        stats = fetcher.stats()

    assert isinstance(result, Page) and result.status == 200
    assert stats["retries"] == 1


@pytest.mark.asyncio
async def test_retries_exhausted_returns_the_last_page(fixture_site: FixtureSite) -> None:
    """When a retryable status never clears, the response itself is the answer
    (status preserved) rather than a synthesised error."""
    url = fixture_site.url("/429?key=exhaust")
    async with make_fetcher(make_config(max_retries=0)) as fetcher:
        result = await fetcher.get(url)

    assert isinstance(result, Page)
    assert result.status == 429


# --------------------------------------------------------------------------
# encoding
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mojibake_route_decodes_sanely(fixture_site: FixtureSite) -> None:
    """UTF-8 bytes served as charset=iso-8859-1.

    latin-1 decoding cannot fail, so a fetcher that trusts the header emits
    'cafÃ©' with no error anywhere -- the mojibake only surfaces much later, in
    the extracted data.
    """
    async with make_fetcher() as fetcher:
        page = await fetcher.get(fixture_site.url("/mojibake"))

    assert isinstance(page, Page)
    assert "�" not in page.text, "no replacement characters"
    assert MOJIBAKE_TEXT in page.text
    assert "Ã©" not in page.text and "â€”" not in page.text, "classic latin-1 mojibake"
    assert page.encoding == "utf-8"


@pytest.mark.asyncio
async def test_meta_charset_is_sniffed_when_header_is_silent(
    fixture_site: FixtureSite,
) -> None:
    """windows-1252 bytes, charset declared only in a <meta> tag."""
    async with make_fetcher() as fetcher:
        page = await fetcher.get(fixture_site.url("/meta-charset"))

    assert isinstance(page, Page)
    assert page.encoding == "windows-1252"
    assert META_CHARSET_TEXT in page.text
    assert "�" not in page.text


@pytest.mark.asyncio
async def test_plain_page_records_header_encoding(fixture_site: FixtureSite) -> None:
    async with make_fetcher() as fetcher:
        page = await fetcher.get(fixture_site.url("/page/2"))

    assert isinstance(page, Page)
    assert page.encoding == "utf-8"


def test_decode_body_ladder() -> None:
    # 1. honest header wins
    assert decode_body("café".encode("utf-8"), "utf-8") == ("café", "utf-8")
    # 2. legacy header over valid UTF-8 bytes: UTF-8 wins (see decode_body docstring)
    assert decode_body("café".encode("utf-8"), "iso-8859-1") == ("café", "utf-8")
    # 3. a genuine latin-1 body is still decoded with latin-1 (invalid as UTF-8)
    text, enc = decode_body("café".encode("latin-1"), "iso-8859-1")
    assert (text, enc) == ("café", "iso-8859-1")
    # 4. no header -> meta sniff
    body = b'<meta charset="windows-1252"><p>' + "café".encode("cp1252")
    assert decode_body(body, None)[1] == "windows-1252"
    # 5. nothing works -> replacement, never an exception
    text, enc = decode_body(b"\xff\xfe\xfd bad", None)
    assert enc == "utf-8/replace" and "�" in text
    # 6. unknown charset name must not raise
    assert decode_body(b"hello", "x-not-a-charset") == ("hello", "utf-8")


def test_meta_charset_helper() -> None:
    assert meta_charset(b'<html><meta charset="UTF-8">') == "utf-8"
    assert meta_charset(
        b'<meta http-equiv="Content-Type" content="text/html; charset=Shift_JIS">'
    ) == "shift_jis"
    assert meta_charset(b"<html><body>no meta here</body></html>") is None
    # Only the first few KB are sniffed; a charset buried in a megabyte of body
    # is not a declaration anyone honours.
    assert meta_charset(b"x" * 9000 + b'<meta charset="utf-8">') is None


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------


def test_parse_retry_after_both_forms() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import formatdate

    assert parse_retry_after("1") == 1.0
    assert parse_retry_after(" 120 ") == 120.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("soon") is None

    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    future = formatdate((now + timedelta(seconds=30)).timestamp(), usegmt=True)
    assert parse_retry_after(future, now=now) == pytest.approx(30.0, abs=1.0)

    past = formatdate((now - timedelta(hours=1)).timestamp(), usegmt=True)
    assert parse_retry_after(past, now=now) == 0.0, "a past date means retry now, not negative"


def test_looks_binary() -> None:
    assert looks_binary(LYING_TYPE_MAGIC + b"whatever")
    assert looks_binary(b"%PDF-1.7")
    assert looks_binary(b"PK\x03\x04")
    assert looks_binary(b"<html>\x00\x00hidden nuls")
    assert not looks_binary(b"<!doctype html>\n<html>\n\t<body>caf\xc3\xa9</body>")
    assert not looks_binary(b"")


# --------------------------------------------------------------------------
# DNS cache (A11)
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dns_cache_hit_on_second_fetch(fixture_site: FixtureSite) -> None:
    """Two fetches of the same host: one lookup, one cache hit."""
    url = fixture_site.url("/page/3")
    async with make_fetcher() as fetcher:
        await fetcher.get(url)
        after_first = fetcher.dns_cache_stats()
        await fetcher.get(fixture_site.url("/page/4"))
        after_second = fetcher.dns_cache_stats()

    assert (after_first["misses"], after_first["hits"]) == (1, 0)
    assert (after_second["misses"], after_second["hits"]) == (1, 1)
    assert after_second["hit_rate"] == pytest.approx(0.5)
    assert after_second["entries"] == 1


@pytest.mark.asyncio
async def test_dns_cache_expires() -> None:
    cache = DnsCache(ttl=0.0)
    await cache.resolve("127.0.0.1", 80)
    await cache.resolve("127.0.0.1", 80)
    stats = cache.stats()
    assert stats["misses"] == 2 and stats["hits"] == 0 and stats["expired"] == 1


@pytest.mark.asyncio
async def test_dns_cache_does_not_rewrite_urls(fixture_site: FixtureSite) -> None:
    """The cached address must never be substituted into the request URL.

    Rewriting host -> IP breaks TLS SNI and every virtual host, so the proof we
    want is that the final URL still carries the hostname we asked for.
    """
    url = fixture_site.url("/page/5")
    async with make_fetcher() as fetcher:
        page = await fetcher.get(url)
        assert fetcher.dns_cache_stats()["entries"] == 1

    assert isinstance(page, Page)
    assert page.final_url == url
    assert fixture_site.host in page.final_url


@pytest.mark.asyncio
async def test_unresolvable_host_is_a_dns_error(fixture_site: FixtureSite) -> None:
    """Resolution failure maps to kind='dns' -- offline, via a stub resolver, so
    the suite never depends on a real nameserver."""

    class _FailingDns(DnsCache):
        async def resolve(self, host: str, port: int = 80) -> tuple[str, ...]:
            raise OSError("stub: nodename nor servname provided")

    async with make_fetcher() as fetcher:
        fetcher.dns = _FailingDns()
        result = await fetcher.get(fixture_site.url("/page/1"))

    assert isinstance(result, FetchError)
    assert result.kind == "dns"
    assert "stub" in result.detail


# --------------------------------------------------------------------------
# lifecycle and stats
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stats_shape_and_histogram(fixture_site: FixtureSite) -> None:
    async with make_fetcher() as fetcher:
        await fetcher.get(fixture_site.url("/page/1"))
        await fetcher.get(fixture_site.url("/gone"))
        await fetcher.get(fixture_site.url("/lying-type"))
        stats = fetcher.stats()

    assert set(stats) >= {
        "requests",
        "pages",
        "bytes",
        "wire_bytes",
        "retries",
        "redirects",
        "status",
        "errors",
        "dns",
    }
    assert stats["requests"] == 3
    assert stats["pages"] == 2
    assert stats["status"] == {200: 2, 404: 1}
    assert stats["errors"] == {"bad_type": 1}
    assert stats["bytes"] > 0
    assert stats["dns"]["hits"] + stats["dns"]["misses"] == 3


@pytest.mark.asyncio
async def test_aclose_is_idempotent(fixture_site: FixtureSite) -> None:
    fetcher = HttpFetcher(make_config())
    await fetcher.get(fixture_site.url("/page/1"))
    await fetcher.aclose()
    await fetcher.aclose()


@pytest.mark.asyncio
async def test_externally_supplied_client_is_not_closed(fixture_site: FixtureSite) -> None:
    """A shared client belongs to the caller; aclose() must not pull it away."""
    client = httpx.AsyncClient(follow_redirects=False, timeout=2.0)
    try:
        fetcher = HttpFetcher(make_config(), client=client)
        assert isinstance(await fetcher.get(fixture_site.url("/page/1")), Page)
        await fetcher.aclose()
        assert not client.is_closed
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_satisfies_fetcher_protocol() -> None:
    from crawler.contracts import Fetcher

    fetcher = HttpFetcher(make_config())
    try:
        assert isinstance(fetcher, Fetcher)
    finally:
        await fetcher.aclose()
