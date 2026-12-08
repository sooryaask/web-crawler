"""A local, offline website that reproduces the ways real crawls go wrong.

WHY this exists
---------------
The failures that matter in a crawl -- infinite calendars, redirect cycles,
soft 404s, bodies that never end, lying ``Content-Type`` headers -- normally
ambush you at page 8,000 of a live crawl, against someone else's server, where
they are slow to reproduce and rude to re-trigger. This module turns every one
of them into a sub-second, deterministic, offline test. Nothing here touches
the network beyond loopback.

Use it two ways:

* as a pytest fixture::

      from tests.fixture_site import fixture_site  # noqa: F401  (pytest fixture)

      def test_something(fixture_site):
          url = fixture_site.url("/page/1")

* standalone, to poke at it by hand::

      python -m tests.fixture_site --port 8999

Design notes that keep the test suite honest:

* The server binds port 0 (ephemeral) by default so parallel checkouts never
  collide on a fixed port.
* ``BaseHTTPRequestHandler.timeout`` is set so a keep-alive connection that
  goes idle cannot pin a handler thread forever. Without it, ``server_close()``
  blocks on a thread parked in ``rfile.readline()`` and the suite "hangs" at
  the very end for reasons that look unrelated to the test that caused it.
* ``/slow`` sleeps on an ``Event`` rather than ``time.sleep`` so shutdown is
  immediate instead of waiting out the trap.
* Broken pipes are expected, not exceptional: a crawler that aborts an
  oversized body *should* hang up mid-write, so the writer swallows
  ``BrokenPipeError``/``ConnectionResetError`` and records how far it got.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit

import pytest

# --------------------------------------------------------------------------
# Tunables the tests assert against. Keep them importable; tests should never
# hard-code these numbers independently of the server that produces them.
# --------------------------------------------------------------------------

NUM_PAGES = 20
"""How many ordinary ``/page/<n>`` documents exist."""

BIG_BYTES = 12 * 1024 * 1024
"""Size of ``/big``. Deliberately larger than CrawlConfig.max_body_bytes (5 MB)."""

BIG_CHUNK = 64 * 1024
"""Write granularity for ``/big``; also the resolution of the abort measurement."""

SLOW_SECONDS = 3.0
"""How long ``/slow`` stalls. Tests use a ~0.5s client timeout, not this."""

REDIRECT_CHAIN_LEN = 10
"""``/redirect-chain/10`` -> ... -> ``/redirect-chain/0``: 10 hops, beats a cap of 5."""

MOJIBAKE_TEXT = "Prix: 12€ — café, naïve, über, şehir"
"""UTF-8 text served under a ``charset=iso-8859-1`` header. Decoding it with the
*declared* charset yields mojibake; the fetcher is expected to notice."""

META_CHARSET_TEXT = "Café crème — “quoted”"
"""Served as windows-1252 bytes with the charset only in a ``<meta>`` tag."""

SOFT_404_MARKER = "Page not found"
LYING_TYPE_MAGIC = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------
# Server state (shared across handler threads; always touch under the lock)
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _SiteState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    stopping: threading.Event = field(default_factory=threading.Event)
    hits: dict[str, int] = field(default_factory=dict)
    bytes_written: dict[str, int] = field(default_factory=dict)
    request_log: list[str] = field(default_factory=list)
    flaky: dict[str, int] = field(default_factory=dict)

    def record(self, path: str, raw: str) -> int:
        with self.lock:
            self.hits[path] = self.hits.get(path, 0) + 1
            self.request_log.append(raw)
            return self.hits[path]

    def add_bytes(self, path: str, n: int) -> None:
        with self.lock:
            self.bytes_written[path] = self.bytes_written.get(path, 0) + n

    def bump_flaky(self, key: str) -> int:
        """Return how many times ``key`` has been hit, counting this one."""
        with self.lock:
            self.flaky[key] = self.flaky.get(key, 0) + 1
            return self.flaky[key]

    def clear(self) -> None:
        with self.lock:
            self.hits.clear()
            self.bytes_written.clear()
            self.request_log.clear()
            self.flaky.clear()


class _TrapServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        self.state = _SiteState()
        self.verbose = False
        super().__init__(addr, handler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Swallow the disconnects that a *correct* crawler causes.

        A client that aborts an oversized body, times out on ``/slow``, or
        recycles an idle keep-alive connection leaves us with
        ``ConnectionResetError``/``BrokenPipeError``. The stock handler prints a
        full traceback for each, which buries real failures in a wall of scary
        stderr during an otherwise-passing run. Anything else still reports.
        """
        exc = sys.exception()
        if isinstance(
            exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)
        ):
            return
        super().handle_error(request, client_address)


# --------------------------------------------------------------------------
# HTML helpers
# --------------------------------------------------------------------------


def _doc(title: str, body: str, *, head: str = "") -> str:
    return (
        "<!doctype html>\n<html lang=\"en\"><head>"
        f"<meta charset=\"utf-8\"><title>{title}</title>{head}"
        f"</head><body>{body}</body></html>\n"
    )


def _links(hrefs: list[tuple[str, str]]) -> str:
    return "<ul>" + "".join(f'<li><a href="{h}">{t}</a></li>' for h, t in hrefs) + "</ul>"


def _json_ld(payload: dict[str, Any]) -> str:
    return (
        '<script type="application/ld+json">'
        + json.dumps(payload, ensure_ascii=False)
        + "</script>"
    )


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _prev_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

ALL_ROUTES: tuple[str, ...] = (
    "/page/1",
    "/redirect-loop/a",
    f"/redirect-chain/{REDIRECT_CHAIN_LEN}",
    "/calendar?date=2026-01",
    "/deep/a",
    "/params?a=1&b=2",
    "/soft-404",
    "/big",
    "/big-declared",
    "/lying-type",
    "/slow",
    "/mojibake",
    "/meta-charset",
    "/echo-headers",
    "/429",
    "/429-date",
    "/robots.txt",
    "/private/secret",
    "/sitemap.xml",
    "/gone",
    "/boom",
)
"""Every trap, linked from ``/``. A crawl seeded at ``/`` reaches all of them."""


class _TrapHandler(BaseHTTPRequestHandler):
    """One method per trap. Each ``_r_*`` returns (status, headers, body)."""

    server_version = "fixture-site/1.0"
    protocol_version = "HTTP/1.1"
    timeout = 0.5  # bounds the lifetime of an idle keep-alive handler thread

    # -- plumbing ---------------------------------------------------------

    @property
    def state(self) -> _SiteState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def log_error(self, fmt: str, *args: Any) -> None:  # noqa: D102
        # Idle-connection timeouts are the normal end of a keep-alive handler
        # here, not an error worth printing during a test run.
        if getattr(self.server, "verbose", False):
            super().log_error(fmt, *args)

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch(body_wanted=False)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch(body_wanted=True)

    def _dispatch(self, *, body_wanted: bool) -> None:
        split = urlsplit(self.path)
        path = split.path
        query = split.query
        self.state.record(path, self.path)

        # Streaming routes own their whole response (no Content-Length).
        if path == "/big":
            self._serve_endless(declare_length=False, body_wanted=body_wanted)
            return
        if path == "/big-declared":
            self._serve_endless(declare_length=True, body_wanted=body_wanted)
            return

        try:
            status, headers, body = self._route(path, query)
        except Exception as exc:  # pragma: no cover - defensive
            status, headers, body = 500, {"Content-Type": "text/plain"}, repr(exc).encode()

        self._send(status, headers, body, body_wanted=body_wanted)

    def _send(
        self,
        status: int,
        headers: dict[str, str],
        body: bytes,
        *,
        body_wanted: bool = True,
    ) -> None:
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body_wanted and body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    # -- routing table ----------------------------------------------------

    def _route(self, path: str, query: str) -> tuple[int, dict[str, str], bytes]:
        html = {"Content-Type": "text/html; charset=utf-8"}

        if path in ("/", "/index.html"):
            return 200, html, self._index().encode()

        if path.startswith("/page/"):
            return self._r_page(path)

        if path == "/redirect-loop/a":
            return 302, {"Location": "/redirect-loop/b"}, b""
        if path == "/redirect-loop/b":
            return 302, {"Location": "/redirect-loop/a"}, b""

        if path.startswith("/redirect-chain/"):
            return self._r_redirect_chain(path)

        if path == "/calendar":
            return 200, html, self._r_calendar(query).encode()

        if path == "/deep" or path.startswith("/deep/"):
            return 200, html, self._r_deep(path).encode()

        if path == "/params":
            return 200, html, self._r_params(query).encode()

        if path == "/soft-404":
            # The nastiest trap in the set: the status line says everything is
            # fine and only the body admits the page is gone. Status-code-only
            # logic marks this a success and happily indexes 10,000 of them.
            body = _doc(
                SOFT_404_MARKER,
                f"<h1>{SOFT_404_MARKER}</h1><p>Sorry, we could not find that page.</p>"
                + _links([("/", "Home")]),
            )
            return 200, html, body.encode()

        if path == "/lying-type":
            # Declares HTML, serves a PNG. Trusting the header here is how
            # binary blobs end up in a text extraction pipeline.
            blob = LYING_TYPE_MAGIC + bytes(range(256)) * 64
            return 200, {"Content-Type": "text/html; charset=utf-8"}, blob

        if path == "/slow":
            # Interruptible: shutdown must not have to wait out the trap.
            self.state.stopping.wait(SLOW_SECONDS)
            return 200, html, _doc("Slow", "<h1>Slow</h1><p>Eventually.</p>").encode()

        if path == "/mojibake":
            # UTF-8 bytes under a latin-1 header. latin-1 decoding never
            # *fails*, it just silently produces garbage -- which is exactly
            # why a fetcher cannot simply trust the declared charset.
            return (
                200,
                {"Content-Type": "text/html; charset=iso-8859-1"},
                _doc("Mojibake", f"<h1>{MOJIBAKE_TEXT}</h1>").encode("utf-8"),
            )

        if path == "/meta-charset":
            doc = (
                "<!doctype html>\n<html><head>"
                '<meta http-equiv="Content-Type" content="text/html; charset=windows-1252">'
                f"<title>Meta charset</title></head><body><h1>{META_CHARSET_TEXT}</h1>"
                "</body></html>\n"
            )
            return 200, {"Content-Type": "text/html"}, doc.encode("windows-1252")

        if path == "/echo-headers":
            # Lets a test prove the User-Agent actually reached the wire, and
            # exercises a non-HTML allowed content type at the same time.
            payload = {k.lower(): v for k, v in self.headers.items()}
            return (
                200,
                {"Content-Type": "application/json; charset=utf-8"},
                json.dumps(payload).encode(),
            )

        if path in ("/429", "/429-date"):
            return self._r_429(path, query)

        if path == "/robots.txt":
            return 200, {"Content-Type": "text/plain; charset=utf-8"}, self._r_robots()

        if path.startswith("/private/"):
            # Reachable on purpose. Politeness is a *policy* decision made by
            # robots.py; if this 404'd, a broken robots parser would still pass.
            body = _doc("Secret", "<h1>Secret area</h1><p>robots.txt disallows this.</p>")
            return 200, html, body.encode()

        if path == "/sitemap.xml":
            return 200, {"Content-Type": "application/xml; charset=utf-8"}, self._r_sitemap()

        if path == "/gone":
            body = _doc("Gone", "<h1>404 Not Found</h1>")
            return 404, html, body.encode()

        if path == "/boom":
            body = _doc("Boom", "<h1>500 Internal Server Error</h1>")
            return 500, html, body.encode()

        return 404, html, _doc("Not found", "<h1>404</h1>").encode()

    # -- individual routes ------------------------------------------------

    def _index(self) -> str:
        pages = [(f"/page/{n}", f"Page {n}") for n in range(1, NUM_PAGES + 1)]
        traps = [(r, r) for r in ALL_ROUTES if not r.startswith("/page/")]
        return _doc(
            "Fixture site",
            "<h1>Fixture site</h1><h2>Pages</h2>"
            + _links(pages)
            + "<h2>Traps</h2>"
            + _links(traps),
        )

    def _r_page(self, path: str) -> tuple[int, dict[str, str], bytes]:
        html = {"Content-Type": "text/html; charset=utf-8"}
        try:
            n = int(path.rsplit("/", 1)[1])
        except ValueError:
            return 404, html, _doc("Not found", "<h1>404</h1>").encode()
        if not 1 <= n <= NUM_PAGES:
            return 404, html, _doc("Not found", "<h1>404</h1>").encode()

        neighbours = [(f"/page/{m}", f"Page {m}") for m in (n - 1, n + 1, (n * 7) % NUM_PAGES + 1) if 1 <= m <= NUM_PAGES]
        body = (
            f"<h1>Page {n}</h1>"
            f"<p>Body text for page {n}. Deterministic, boring, and exactly as long as it looks.</p>"
            + _json_ld(
                {
                    "@context": "https://schema.org",
                    "@type": "Article",
                    "headline": f"Page {n}",
                    "datePublished": f"2026-01-{n:02d}",
                    "author": {"@type": "Person", "name": "Fixture Author"},
                    "articleSection": "fixtures",
                }
            )
            + _links(neighbours + [("/", "Home"), ("/calendar?date=2026-01", "Calendar")])
        )
        return 200, html, _doc(f"Page {n}", body).encode()

    def _r_redirect_chain(self, path: str) -> tuple[int, dict[str, str], bytes]:
        html = {"Content-Type": "text/html; charset=utf-8"}
        try:
            n = int(path.rsplit("/", 1)[1])
        except ValueError:
            return 404, html, _doc("Not found", "<h1>404</h1>").encode()
        if n <= 0:
            body = _doc("Chain end", "<h1>End of chain</h1>" + _links([("/", "Home")]))
            return 200, html, body.encode()
        return 302, {"Location": f"/redirect-chain/{n - 1}"}, b""

    def _r_calendar(self, query: str) -> str:
        """Infinite calendar: every month links to the next one, forever.

        No cycle, no repeated path segment, every URL distinct and every page
        legitimately different -- which is why naive dedupe never saves you and
        a crawl can spend its entire budget in here.
        """
        params = dict(parse_qsl(query))
        raw = params.get("date", "")
        try:
            year, month = (int(x) for x in raw.split("-", 1))
            datetime(year, month, 1)
        except (ValueError, TypeError):
            now = datetime.now(timezone.utc)
            year, month = now.year, now.month
        ny, nm = _next_month(year, month)
        py, pm = _prev_month(year, month)
        days = _links(
            [(f"/calendar?date={year:04d}-{month:02d}&day={d}", f"{d}") for d in (1, 8, 15, 22)]
        )
        return _doc(
            f"Calendar {year:04d}-{month:02d}",
            f"<h1>{year:04d}-{month:02d}</h1>"
            + _links(
                [
                    (f"/calendar?date={ny:04d}-{nm:02d}", "Next month"),
                    (f"/calendar?date={py:04d}-{pm:02d}", "Previous month"),
                ]
            )
            + days,
        )

    def _r_deep(self, path: str) -> str:
        """Path-segment repetition: /deep/a/b/a/b/... with no bottom.

        Each page links one segment deeper, alternating a/b, so the URL grows
        without bound while the content stays the same shape.
        """
        segments = [s for s in path.split("/") if s][1:]
        last = segments[-1] if segments else "b"
        nxt = "b" if last == "a" else "a"
        child = f"{path.rstrip('/')}/{nxt}"
        return _doc(
            f"Deep {len(segments)}",
            f"<h1>Depth {len(segments)}</h1><p>Path: /{'/'.join(segments)}</p>"
            + _links([(child, "Deeper"), ("/deep/a", "Restart"), ("/", "Home")]),
        )

    def _r_params(self, query: str) -> str:
        """Query-parameter explosion: n params with k values each = k**n URLs.

        Facet/filter UIs generate this shape by accident. Every link is a
        distinct URL serving near-identical content.
        """
        params = parse_qsl(query)
        if not params:
            params = [("a", "1")]
        values = ("1", "2", "3")
        names = "abcdef"
        out: list[tuple[str, str]] = []
        for i, (k, v) in enumerate(params):
            for nv in values:
                if nv == v:
                    continue
                mutated = list(params)
                mutated[i] = (k, nv)
                qs = urlencode(mutated)
                out.append((f"/params?{qs}", qs))
        used = {k for k, _ in params}
        for name in names:
            if name in used:
                continue
            for nv in values:
                qs = urlencode(params + [(name, nv)])
                out.append((f"/params?{qs}", qs))
            if len(out) > 24:
                break
        return _doc(
            "Params",
            f"<h1>Params</h1><p>{urlencode(params)}</p>" + _links(out + [("/", "Home")]),
        )

    def _r_429(self, path: str, query: str) -> tuple[int, dict[str, str], bytes]:
        """429 on the first hit per key, 200 afterwards.

        ``key`` namespaces the counter so independent tests do not consume each
        other's first hit.
        """
        html = {"Content-Type": "text/html; charset=utf-8"}
        key = dict(parse_qsl(query)).get("key", "default")
        count = self.state.bump_flaky(f"{path}:{key}")
        if count == 1:
            if path == "/429-date":
                when = formatdate(
                    (datetime.now(timezone.utc) + timedelta(seconds=1)).timestamp(),
                    usegmt=True,
                )
            else:
                when = "1"
            headers = {**html, "Retry-After": when}
            body = _doc("Too many requests", "<h1>429 Too Many Requests</h1>")
            return 429, headers, body.encode()
        body = _doc("Recovered", f"<h1>Recovered after {count} hits</h1>")
        return 200, html, body.encode()

    def _r_robots(self) -> bytes:
        host = self.headers.get("Host", "localhost")
        return (
            "User-agent: *\n"
            "Disallow: /private/\n"
            "Crawl-delay: 0\n"
            "\n"
            f"Sitemap: http://{host}/sitemap.xml\n"
        ).encode()

    def _r_sitemap(self) -> bytes:
        host = self.headers.get("Host", "localhost")
        urls = "".join(
            f"<url><loc>http://{host}/page/{n}</loc>"
            f"<lastmod>2026-01-{n:02d}</lastmod><priority>0.5</priority></url>"
            for n in (1, 2, 3, 4, 5)
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            f"{urls}</urlset>"
        ).encode()

    # -- the streaming trap ----------------------------------------------

    def _serve_endless(self, *, declare_length: bool, body_wanted: bool) -> None:
        """Stream ~12 MB of HTML.

        Two flavours, because both lies happen in the wild:

        * ``/big`` sends no ``Content-Length`` at all (framed by connection
          close), so only a streaming guard can stop it.
        * ``/big-declared`` advertises the true length up front, which a
          fetcher should reject from the headers alone, downloading 0 bytes.

        Writes are chunked and tolerate the client hanging up -- an aborted
        download is the *correct* client behaviour, and ``bytes_written``
        records how far we actually got.
        """
        path = "/big-declared" if declare_length else "/big"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        if declare_length:
            self.send_header("Content-Length", str(BIG_BYTES))
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if not body_wanted:
            return

        head = b"<!doctype html><html><head><title>Big</title></head><body><h1>Big</h1><p>"
        filler = (b"0123456789abcdef" * (BIG_CHUNK // 16))[:BIG_CHUNK]
        written = 0
        try:
            self.wfile.write(head)
            written += len(head)
            # Counters are published per chunk, not at the end: a test asserting
            # "the server never got to write 12 MB" has to be able to read the
            # number while the aborted handler is still unwinding.
            self.state.add_bytes(path, len(head))
            while written < BIG_BYTES and not self.state.stopping.is_set():
                take = min(BIG_CHUNK, BIG_BYTES - written)
                self.wfile.write(filler[:take])
                written += take
                self.state.add_bytes(path, take)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            self.state.bump_flaky(f"aborted:{path}")
            self.close_connection = True


# --------------------------------------------------------------------------
# Lifecycle wrapper
# --------------------------------------------------------------------------


class FixtureSite:
    """Owns the background HTTP server. ``start()``/``stop()`` or context manager."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, *, verbose: bool = False) -> None:
        self._host = host
        self._port = port
        self._verbose = verbose
        self._server: _TrapServer | None = None
        self._thread: threading.Thread | None = None

    # -- lifecycle --------------------------------------------------------

    def start(self) -> FixtureSite:
        if self._server is not None:
            return self
        server = _TrapServer((self._host, self._port), _TrapHandler)
        server.verbose = self._verbose
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="fixture-site",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Shut down with no thread left behind.

        Order matters: signal ``/slow`` and ``/big`` to bail out first, then
        stop accepting, then ``server_close()`` -- which joins the handler
        threads. Handlers have a socket timeout so an idle keep-alive
        connection cannot stall this.
        """
        server, thread = self._server, self._thread
        self._server = self._thread = None
        if server is None:
            return
        server.state.stopping.set()
        server.shutdown()
        server.server_close()
        if thread is not None:
            thread.join(timeout=10.0)
            if thread.is_alive():  # pragma: no cover - would be a real bug
                raise RuntimeError("fixture-site thread failed to stop")

    def __enter__(self) -> FixtureSite:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- addressing -------------------------------------------------------

    @property
    def server(self) -> _TrapServer:
        if self._server is None:
            raise RuntimeError("FixtureSite is not started")
        return self._server

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    @property
    def host(self) -> str:
        return self._host

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.port}"

    def url(self, path: str = "/") -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_url + path

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- introspection for assertions -------------------------------------

    def hits(self, path: str) -> int:
        with self.server.state.lock:
            return self.server.state.hits.get(path, 0)

    def bytes_written(self, path: str) -> int:
        """Bytes the server actually managed to push for ``path``."""
        with self.server.state.lock:
            return self.server.state.bytes_written.get(path, 0)

    def requested(self) -> list[str]:
        with self.server.state.lock:
            return list(self.server.state.request_log)

    def aborted(self, path: str) -> int:
        """How many times a streaming write to ``path`` was cut off by the client."""
        with self.server.state.lock:
            return self.server.state.flaky.get(f"aborted:{path}", 0)

    def reset(self) -> None:
        """Clear hit counters and flaky-route state (per-test isolation)."""
        self.server.state.clear()


# --------------------------------------------------------------------------
# pytest fixture
# --------------------------------------------------------------------------

_SHARED: dict[str, Any] = {"site": None, "refs": 0}


@pytest.fixture(scope="session")
def fixture_site() -> Iterator[FixtureSite]:
    """One server for the whole session, reference-counted.

    Import this into a test module to use it. The refcount matters because the
    fixture object is re-registered per importing module, so a plain
    session-scoped fixture would otherwise start one server per test file.
    """
    if _SHARED["site"] is None:
        _SHARED["site"] = FixtureSite().start()
    _SHARED["refs"] += 1
    try:
        yield _SHARED["site"]
    finally:
        _SHARED["refs"] -= 1
        if _SHARED["refs"] <= 0 and _SHARED["site"] is not None:
            _SHARED["site"].stop()
            _SHARED["site"] = None


# --------------------------------------------------------------------------
# Standalone entry point
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the crawler trap fixture site.")
    parser.add_argument("--port", type=int, default=8999, help="port to bind (0 = ephemeral)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--quiet", action="store_true", help="suppress request logging")
    args = parser.parse_args(argv)

    site = FixtureSite(args.host, args.port, verbose=not args.quiet).start()
    print(f"fixture site: {site.base_url}")
    for route in ALL_ROUTES:
        print(f"  {site.base_url}{route}")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        site.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
