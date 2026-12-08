"""Tests that the fixture site's traps are real.

This file deliberately tests the *target*, not a detector. ``crawler/traps.py``
is someone else's module; its tests will assert that a detector catches these
shapes. What has to be true first is that the shapes exist and behave the way a
hostile real site behaves -- otherwise a trap detector can pass its own tests
while being useless.

Everything runs against the local fixture server. No external network.
"""

from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from crawler.contracts import CrawlConfig, FetchError, Page
from crawler.fetcher import HttpFetcher
from tests.fixture_site import (
    ALL_ROUTES,
    BIG_BYTES,
    LYING_TYPE_MAGIC,
    META_CHARSET_TEXT,
    MOJIBAKE_TEXT,
    NUM_PAGES,
    REDIRECT_CHAIN_LEN,
    SOFT_404_MARKER,
    FixtureSite,
    fixture_site,  # noqa: F401  -- re-exported so pytest can find the fixture
)

HREF_RE = re.compile(r'href="([^"]+)"')


def hrefs(html: str) -> list[str]:
    return HREF_RE.findall(html)


@pytest.fixture
def client(fixture_site: FixtureSite):
    """Raw HTTP, no crawler logic: these tests assert what the *server* does."""
    with httpx.Client(base_url=fixture_site.base_url, timeout=5.0, follow_redirects=False) as c:
        yield c


# --------------------------------------------------------------------------
# reachability: a crawl seeded at / can find every trap
# --------------------------------------------------------------------------


def test_index_links_every_route(client: httpx.Client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    linked = set(hrefs(response.text))
    missing = [route for route in ALL_ROUTES if route not in linked]
    assert not missing, f"unreachable from the index: {missing}"


def test_normal_pages_cross_link_and_carry_structure(client: httpx.Client) -> None:
    response = client.get("/page/7")
    assert response.status_code == 200
    assert "<h1>Page 7</h1>" in response.text
    assert 'type="application/ld+json"' in response.text
    assert '"@type": "Article"' in response.text
    links = hrefs(response.text)
    assert "/page/6" in links and "/page/8" in links
    assert client.get(f"/page/{NUM_PAGES}").status_code == 200
    assert client.get(f"/page/{NUM_PAGES + 1}").status_code == 404


# --------------------------------------------------------------------------
# redirect traps
# --------------------------------------------------------------------------


def test_redirect_loop_is_a_true_cycle(client: httpx.Client) -> None:
    first = client.get("/redirect-loop/a")
    assert first.status_code == 302
    assert first.headers["location"] == "/redirect-loop/b"
    second = client.get("/redirect-loop/b")
    assert second.status_code == 302
    assert second.headers["location"] == "/redirect-loop/a", "cycles back, forever"


def test_redirect_chain_is_long_enough_to_beat_a_cap_of_five(client: httpx.Client) -> None:
    path = f"/redirect-chain/{REDIRECT_CHAIN_LEN}"
    hops = 0
    while True:
        response = client.get(path)
        if response.status_code != 302:
            break
        path = response.headers["location"]
        hops += 1
        assert hops <= 20, "chain should terminate, not loop"
    assert response.status_code == 200
    assert hops == REDIRECT_CHAIN_LEN
    assert hops > CrawlConfig().max_redirects


# --------------------------------------------------------------------------
# infinite-space traps
# --------------------------------------------------------------------------


def test_calendar_is_an_infinite_trap(client: httpx.Client) -> None:
    """Every month links to the next, so the URL space has no end.

    Note what makes this nasty: no URL repeats, no path segment repeats, and
    every page is genuinely different content. Nothing but a budget or a
    heuristic stops it.
    """
    path = "/calendar?date=2026-11"
    seen: list[str] = []
    for _ in range(8):
        response = client.get(path)
        assert response.status_code == 200
        seen.append(path)
        nxt = [h for h in hrefs(response.text) if "date=" in h]
        assert nxt, "a calendar page must offer another month"
        path = nxt[0]

    assert len(set(seen)) == len(seen), "every step is a distinct URL"
    # It crosses a year boundary rather than wrapping around to a seen URL.
    months = [parse_qs(urlsplit(u).query)["date"][0] for u in seen]
    assert months[:4] == ["2026-11", "2026-12", "2027-01", "2027-02"], months


def test_deep_path_is_an_unbounded_repetition_trap(client: httpx.Client) -> None:
    """/deep/a/b/a/b/... grows one segment at a time with no bottom.

    This is the shape ``max_repeated_segments`` exists for.
    """
    path = "/deep/a"
    depths: list[int] = []
    for _ in range(8):
        response = client.get(path)
        assert response.status_code == 200
        segments = [s for s in urlsplit(path).path.split("/") if s][1:]
        depths.append(len(segments))
        deeper = [h for h in hrefs(response.text) if h.startswith(path + "/")]
        assert deeper, f"no deeper link from {path}"
        path = deeper[0]

    assert depths == list(range(1, 9)), depths
    final = [s for s in urlsplit(path).path.split("/") if s][1:]
    assert set(final) == {"a", "b"}
    assert final.count("a") >= 4, f"segments must repeat: {final}"
    assert final.count("a") > CrawlConfig().max_repeated_segments


def test_query_parameters_explode(client: httpx.Client) -> None:
    """Facet-style parameter explosion: k values x n params of near-identical pages."""
    response = client.get("/params?a=1&b=2")
    assert response.status_code == 200
    level1 = {h for h in hrefs(response.text) if h.startswith("/params?")}
    assert len(level1) >= 10, f"only {len(level1)} permutations"

    level2: set[str] = set()
    for link in sorted(level1)[:3]:
        child = client.get(link)
        assert child.status_code == 200
        level2 |= {h for h in hrefs(child.text) if h.startswith("/params?")}

    assert len(level2 - level1) > 5, "following links must keep producing new URLs"
    # Distinct URLs, same shape of content -- the thing dedupe has to notice.
    assert all("<h1>Params</h1>" in client.get(u).text for u in sorted(level2)[:3])


# --------------------------------------------------------------------------
# content-level traps
# --------------------------------------------------------------------------


def test_soft_404_returns_200(client: httpx.Client) -> None:
    """The status line says success; only the body admits the page is gone.

    Any pipeline that filters on ``status == 200`` indexes these happily.
    """
    response = client.get("/soft-404")
    assert response.status_code == 200
    assert SOFT_404_MARKER in response.text
    assert response.headers["content-type"].startswith("text/html")


def test_lying_content_type_serves_binary_as_html(client: httpx.Client) -> None:
    response = client.get("/lying-type")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.content.startswith(LYING_TYPE_MAGIC), "header says HTML, bytes say PNG"
    assert b"\x00" in response.content


def test_mojibake_route_header_contradicts_its_bytes(client: httpx.Client) -> None:
    response = client.get("/mojibake")
    assert response.headers["content-type"] == "text/html; charset=iso-8859-1"
    # The bytes are UTF-8; latin-1 "succeeds" and produces garbage.
    assert MOJIBAKE_TEXT in response.content.decode("utf-8")
    assert MOJIBAKE_TEXT not in response.content.decode("iso-8859-1")


def test_meta_charset_route_declares_only_in_html(client: httpx.Client) -> None:
    response = client.get("/meta-charset")
    assert "charset" not in response.headers["content-type"]
    assert b"charset=windows-1252" in response.content
    assert META_CHARSET_TEXT in response.content.decode("windows-1252")


def test_slow_route_outlasts_a_short_timeout(client: httpx.Client) -> None:
    with pytest.raises(httpx.ReadTimeout):
        client.get("/slow", timeout=0.3)


def test_429_then_200_with_retry_after(client: httpx.Client) -> None:
    first = client.get("/429?key=trap")
    assert first.status_code == 429
    assert first.headers["retry-after"] == "1"
    second = client.get("/429?key=trap")
    assert second.status_code == 200
    assert "Recovered" in second.text


def test_429_date_variant_uses_an_http_date(client: httpx.Client) -> None:
    first = client.get("/429-date?key=trapdate")
    assert first.status_code == 429
    assert "GMT" in first.headers["retry-after"], first.headers["retry-after"]


def test_big_route_has_no_content_length_and_can_be_cut_off(
    client: httpx.Client, fixture_site: FixtureSite
) -> None:
    """The body is unbounded from the client's point of view until it ends.

    No Content-Length means a fetcher that waits for the header to tell it the
    size downloads all 12 MB.
    """
    before = fixture_site.bytes_written("/big")
    pulled = 0
    with client.stream("GET", "/big") as response:
        assert response.status_code == 200
        assert "content-length" not in response.headers
        assert response.headers["content-type"].startswith("text/html")
        for chunk in response.iter_bytes(65536):
            pulled += len(chunk)
            if pulled >= 200_000:
                break  # hang up early, as a size-guarded fetcher does

    deadline = time.monotonic() + 5.0
    while fixture_site.bytes_written("/big") == before and time.monotonic() < deadline:
        time.sleep(0.01)
    written = fixture_site.bytes_written("/big") - before
    assert written > 0
    assert written < BIG_BYTES, f"server pushed {written} of {BIG_BYTES} bytes after we hung up"


def test_big_declared_advertises_its_real_size(client: httpx.Client) -> None:
    response = client.head("/big-declared")
    assert int(response.headers["content-length"]) == BIG_BYTES
    assert BIG_BYTES > CrawlConfig().max_body_bytes


# --------------------------------------------------------------------------
# robots / sitemap targets
# --------------------------------------------------------------------------


def test_robots_txt_content(client: httpx.Client) -> None:
    response = client.get("/robots.txt")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "User-agent: *" in body
    assert "Disallow: /private/" in body
    assert "Crawl-delay: 0" in body
    assert re.search(r"^Sitemap: https?://\S+/sitemap\.xml$", body, re.MULTILINE), body


def test_private_area_is_reachable_so_robots_has_a_real_target(client: httpx.Client) -> None:
    """Served with a 200 on purpose.

    If /private/secret 404'd, a crawler with a broken robots parser would look
    compliant. The URL has to work for "we chose not to fetch it" to mean
    anything.
    """
    response = client.get("/private/secret")
    assert response.status_code == 200
    assert "Secret area" in response.text


def test_sitemap_is_a_valid_urlset(client: httpx.Client) -> None:
    response = client.get("/sitemap.xml")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    root = ET.fromstring(response.text)
    assert root.tag.endswith("urlset")
    locs = [el.text or "" for el in root.iter() if el.tag.endswith("loc")]
    assert len(locs) == 5
    assert all(re.search(r"/page/\d+$", loc) for loc in locs), locs
    for loc in locs:
        assert client.get(urlsplit(loc).path).status_code == 200


def test_real_error_statuses(client: httpx.Client) -> None:
    assert client.get("/gone").status_code == 404
    assert client.get("/boom").status_code == 500
    assert client.get("/no-such-route").status_code == 404


def test_echo_headers_reflects_the_request(client: httpx.Client) -> None:
    response = client.get("/echo-headers", headers={"User-Agent": "probe/1.0"})
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["user-agent"] == "probe/1.0"


# --------------------------------------------------------------------------
# the traps as seen through the fetcher (what traps.py will be handed)
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetcher_classifies_every_trap(fixture_site: FixtureSite) -> None:
    """One sweep over the whole site, asserting the IO layer's verdict per trap.

    This is the integration view: whatever the trap detector does next, these
    are the inputs it will actually receive.
    """
    config = CrawlConfig(
        timeout=1.0,
        max_retries=0,
        max_body_bytes=400_000,
        max_redirects=5,
        allowed_content_types=("text/html", "application/xhtml+xml", "application/json", "text/plain", "application/xml"),
    )
    expected: dict[str, tuple[str, object]] = {
        "/": ("page", 200),
        "/page/1": ("page", 200),
        "/soft-404": ("page", 200),
        "/calendar?date=2026-01": ("page", 200),
        "/deep/a/b/a/b": ("page", 200),
        "/params?a=1&b=2": ("page", 200),
        "/gone": ("page", 404),
        "/boom": ("page", 500),
        "/private/secret": ("page", 200),
        "/robots.txt": ("page", 200),
        "/sitemap.xml": ("page", 200),
        "/429?key=sweep": ("page", 429),  # max_retries=0, so the 429 itself comes back
        "/redirect-loop/a": ("error", "redirect_loop"),
        "/redirect-chain/10": ("error", "too_many_redirects"),
        "/big": ("error", "too_large"),
        "/big-declared": ("error", "too_large"),
        "/lying-type": ("error", "bad_type"),
        "/slow": ("error", "timeout"),
    }

    fetcher = HttpFetcher(config, backoff_base=0.01)
    try:
        for path, (kind, detail) in expected.items():
            result = await fetcher.get(fixture_site.url(path))
            if kind == "page":
                assert isinstance(result, Page), f"{path}: expected Page, got {result!r}"
                assert result.status == detail, f"{path}: status {result.status}"
            else:
                assert isinstance(result, FetchError), f"{path}: expected FetchError, got {result!r}"
                assert result.kind == detail, f"{path}: kind {result.kind} ({result.detail})"
    finally:
        await fetcher.aclose()


@pytest.mark.asyncio
async def test_crawling_the_calendar_never_runs_out_of_new_urls(
    fixture_site: FixtureSite,
) -> None:
    """A 20-step walk through the calendar yields 20 distinct successful pages.

    Concretely: an unguarded crawl spends its entire page budget in here.
    """
    config = CrawlConfig(timeout=2.0, max_retries=0)
    fetcher = HttpFetcher(config, backoff_base=0.01)
    seen: set[str] = set()
    try:
        url = fixture_site.url("/calendar?date=2026-01")
        for _ in range(20):
            page = await fetcher.get(url)
            assert isinstance(page, Page) and page.status == 200
            assert url not in seen
            seen.add(url)
            nxt = [h for h in hrefs(page.text) if "date=" in h and "day=" not in h]
            url = fixture_site.url(nxt[0])
    finally:
        await fetcher.aclose()
    assert len(seen) == 20


# --------------------------------------------------------------------------
# the fixture server itself
# --------------------------------------------------------------------------


def test_fixture_site_starts_and_stops_without_leaking_threads() -> None:
    """A test server that leaves threads behind makes the whole suite look hung."""
    before = {t.ident for t in threading.enumerate()}
    site = FixtureSite().start()
    try:
        assert site.alive
        with httpx.Client(timeout=5.0) as c:
            assert c.get(site.url("/page/1")).status_code == 200
    finally:
        site.stop()

    assert not site.alive
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        leftover = {t.ident for t in threading.enumerate()} - before
        if not leftover:
            break
        time.sleep(0.05)
    leftover = {t.name for t in threading.enumerate() if t.ident not in before}
    assert not leftover, f"threads survived shutdown: {leftover}"


def test_fixture_site_stop_is_idempotent() -> None:
    site = FixtureSite().start()
    site.stop()
    site.stop()


def test_fixture_site_shuts_down_while_a_slow_request_is_in_flight() -> None:
    """``/slow`` sleeps on an Event, so shutdown does not have to wait it out."""
    site = FixtureSite().start()
    results: list[object] = []

    def hit_slow() -> None:
        try:
            with httpx.Client(timeout=0.3) as c:
                results.append(c.get(site.url("/slow")).status_code)
        except Exception as exc:  # expected: we time out long before the server replies
            results.append(type(exc).__name__)

    worker = threading.Thread(target=hit_slow, name="slow-probe")
    worker.start()
    time.sleep(0.2)  # ensure the handler is parked inside /slow
    started = time.monotonic()
    site.stop()
    elapsed = time.monotonic() - started
    worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert elapsed < 2.0, f"shutdown waited out the slow route ({elapsed:.2f}s)"
    # Either outcome is correct and both prove the point: the stop event frees
    # the parked handler at once, so it either answers immediately or the client
    # gives up first. What must not happen is a 3s shutdown.
    assert results and results[0] in (200, "ReadTimeout"), results


def test_standalone_runner_is_wired_up() -> None:
    from tests import fixture_site as module

    assert callable(module.main)
    assert module.__name__ == "tests.fixture_site"


def test_client_disconnects_do_not_print_tracebacks(capfd: pytest.CaptureFixture[str]) -> None:
    """A crawler that hangs up (size guard, timeout, pool recycling) is behaving
    correctly; the stock socketserver handler prints a traceback per disconnect
    and buries real failures in noise."""
    site = FixtureSite().start()
    try:
        capfd.readouterr()
        try:
            raise ConnectionResetError(54, "Connection reset by peer")
        except ConnectionResetError:
            site.server.handle_error(None, ("127.0.0.1", 0))
        assert capfd.readouterr().err == ""

        try:
            raise ValueError("a real bug")
        except ValueError:
            site.server.handle_error(None, ("127.0.0.1", 0))
        assert "ValueError" in capfd.readouterr().err, "real errors must still surface"
    finally:
        site.stop()
