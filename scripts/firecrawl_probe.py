#!/usr/bin/env python3
"""Settle, empirically, what Firecrawl's ``rawHtml`` actually contains.

Firecrawl's docs call ``rawHtml`` "unmodified HTML as received from the page"
without saying whether that is captured before or after the headless browser
runs JavaScript. The whole value of routing through Firecrawl rests on the
answer, and the answer is cheaply measurable.

``quotes.toscrape.com/js/`` is the right instrument: its HTTP response body
contains **zero** ``.quote`` nodes and its rendered DOM contains **ten**. So:

    plain HTTP = 0 and Firecrawl = 10   ->  rawHtml is the RENDERED DOM
    plain HTTP = 0 and Firecrawl = 0    ->  rawHtml is the raw response, and
                                            Firecrawl buys us nothing here

The plain-HTTP leg is free. The Firecrawl leg costs exactly one credit.

    .venv/bin/python scripts/firecrawl_probe.py
    .venv/bin/python scripts/firecrawl_probe.py --url https://example.com/spa

With ``--url`` the quote-count check is meaningless, so the script falls back
to comparing document sizes and reporting whether JSON-LD and ``<meta>`` tags
survived -- the two extraction rungs that Firecrawl's *cleaned* ``html``
format would have destroyed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from crawler.contracts import CrawlConfig, FetchError, Page
from crawler.credentials import ensure_env_loaded
from crawler.fetcher import HttpFetcher
from crawler.firecrawl import FIRECRAWL_KEY_ENV, FirecrawlFetcher
from crawler.robots import Robots

JS_TARGET = "https://quotes.toscrape.com/js/"
EXPECTED_QUOTES = 10


def _count(html: str, selector: str) -> int:
    from selectolax.lexbor import LexborHTMLParser

    return len(LexborHTMLParser(html).css(selector))


def _describe(html: str) -> str:
    ld = _count(html, 'script[type="application/ld+json"]')
    meta = _count(html, "meta[property], meta[name]")
    return f"{len(html):>8,} chars   ld+json={ld}   meta={meta}"


async def _fetch(fetcher, url: str, label: str) -> Page | None:
    result = await fetcher.get(url)
    if isinstance(result, FetchError):
        print(f"  {label:<10} FAILED  {result.kind}: {result.detail}")
        return None
    print(f"  {label:<10} HTTP {result.status}   {_describe(result.text)}")
    return result


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=JS_TARGET)
    ap.add_argument("--wait", type=int, default=0, metavar="MS",
                    help="extra settle time for a slow SPA")
    args = ap.parse_args(argv)

    env = ensure_env_loaded()
    url = args.url
    is_reference = url.rstrip("/") == JS_TARGET.rstrip("/")

    print("=" * 76)
    print("FIRECRAWL rawHtml PROBE -- does it contain the rendered DOM?")
    print("=" * 76)
    print(f"  target     {url}")
    print(f"  .env       {env.summary()}")

    config = CrawlConfig(max_retries=2, timeout=30.0)

    # robots.txt governs this probe like any other request. quotes.toscrape.com
    # has no robots.txt (404 => allow all), so this passes -- but it passes
    # because it was CHECKED, which is the point.
    robots = Robots(config)
    try:
        if not await robots.allowed(url):
            print(f"\n  robots.txt disallows {url} -- not fetching.")
            return 2
        print("  robots     allowed")
    finally:
        await robots.aclose() if hasattr(robots, "aclose") else None

    key_set = bool(__import__("os").environ.get(FIRECRAWL_KEY_ENV, "").strip())
    print(f"  {FIRECRAWL_KEY_ENV:<11}{'set' if key_set else 'NOT SET (keyless: low rate limit)'}")
    print("\n  Firecrawl leg costs 1 credit. The HTTP leg is free.\n")

    http = HttpFetcher(config)
    fire = FirecrawlFetcher(config, wait_for_ms=args.wait)
    try:
        plain = await _fetch(http, url, "http")
        rendered = await _fetch(fire, url, "firecrawl")
    finally:
        await http.aclose()
        await fire.aclose()

    if plain is None or rendered is None:
        print("\n  VERDICT  inconclusive -- a leg failed (see above)")
        return 1

    print()
    if is_reference:
        a, b = _count(plain.text, ".quote"), _count(rendered.text, ".quote")
        print(f"  .quote nodes:  http={a}   firecrawl={b}   (expected 0 and {EXPECTED_QUOTES})")
        if a == 0 and b >= EXPECTED_QUOTES:
            print("\n  VERDICT  rawHtml IS the rendered DOM. Firecrawl earns its keep:")
            print("           --fetcher firecrawl unlocks JS-rendered targets.")
            return 0
        if a == 0 and b == 0:
            print("\n  VERDICT  rawHtml is the PRE-JavaScript body. Firecrawl adds")
            print("           nothing over --fetcher http for JS sites; revisit the")
            print("           format choice in crawler/firecrawl.py before relying")
            print("           on it. Consider requesting the 'links' format too.")
            return 1
        print("\n  VERDICT  unexpected counts -- the fixture page may have changed.")
        return 1

    grew = len(rendered.text) > len(plain.text) * 1.2
    print(f"  VERDICT  {'firecrawl returned a substantially larger document' if grew else 'documents are comparable in size'}")
    print("           (with --url the quote-count test does not apply; compare")
    print("            the ld+json and meta counts above -- if Firecrawl's are")
    print("            lower, the extraction ladder is losing rungs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
