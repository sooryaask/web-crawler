"""Show which research sources are reachable right now, and what unlocks the rest.

    .venv/bin/python scripts/check_sources.py            # status
    .venv/bin/python scripts/check_sources.py --probe     # also re-probe live

Every access fact in the registry was measured, not assumed. `--probe` re-checks
robots.txt and real HTTP reachability so the registry can be corrected when a
site changes its policy.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

import sys as _sys
from pathlib import Path as _Path

# Running `python scripts/foo.py` puts `scripts/` on sys.path, not the repo
# root, so `import crawler` fails. The repo is deliberately not pip-installed
# (no packaging step for a project you clone and run), so each script puts the
# root on the path itself. Without this, every command in the README is wrong.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from crawler.sources import (
    REGISTRY,
    Access,
    available,
    present_keys,
    robots_governs,
    unavailable,
)

BOX = "=" * 76


def status() -> int:
    # Seed from `.env` before reading anything, and report what that did --
    # "credentials set: none" when a `.env` sits right there unparsed is the
    # single most confusing thing this script could print.
    from crawler.credentials import ensure_env_loaded

    env_load = ensure_env_loaded()
    keys = present_keys()
    usable = available(keys_present=keys)
    rest = unavailable(keys_present=keys)

    print(BOX)
    print("RESEARCH SOURCES")
    print(BOX)
    contact = os.environ.get("CRAWLER_CONTACT", "").strip()
    print(f"  CRAWLER_CONTACT : {contact or 'NOT SET  <- SEC EDGAR needs this'}")
    print(f"  credentials set : {', '.join(sorted(keys)) or 'none'}")
    print(f"  .env            : {env_load.summary()}")
    for warning in env_load.warnings:
        print(f"  !               {warning}")
    if not keys:
        print("                    (no credentials -> keyed sources are skipped,")
        print("                     not failed; see KEYED below for signup URLs)")
    print()

    print(f"USABLE NOW ({len(usable)})")
    for s in usable:
        print(f"  [{s.access.value:9}] {s.label}")
        if s.note:
            print(f"               {s.note.splitlines()[0][:66]}")
    print()

    free = [s for s in rest if s.env_key and s.access is Access.KEYED_API]
    paid = [s for s in rest if s.access is Access.PAID_API]
    blocked = [s for s in rest if s.access is Access.BLOCKED]

    if free:
        print(f"FREE KEY AWAY ({len(free)}) -- highest value for the effort")
        for s in free:
            print(f"  {s.label}")
            print(f"     export {s.env_key}=...")
            print(f"     {s.signup}")
        print()

    if paid:
        print(f"COMMERCIAL LICENCE ({len(paid)})")
        for s in paid:
            print(f"  {s.label:52} {s.env_key or '-'}")
        print()

    if blocked:
        print(f"NO PERMITTED ROUTE ({len(blocked)}) -- will never be crawled")
        for s in blocked:
            first = (s.note or "").splitlines()[0] if s.note else ""
            print(f"  {s.label}")
            if first:
                print(f"     {first[:68]}")
        print()

    print(BOX)
    print(f"  {len(usable)} of {len(REGISTRY)} sources usable; "
          f"{len(free)} more are one free key away")
    print(BOX)
    return 0


async def probe() -> int:
    from crawler.contracts import CrawlConfig
    from crawler.fetcher import HttpFetcher
    from crawler.robots import Robots

    print()
    print(BOX)
    print("LIVE PROBE -- robots.txt and real HTTP reachability")
    print(BOX)
    cfg = CrawlConfig(timeout=20, max_retries=1)
    robots = Robots(cfg)
    fetcher = HttpFetcher(cfg, prefetch_dns=False)

    print(f"{'source':22} {'robots':>8} {'http':>6}  registry says")
    print("-" * 76)
    drift: list[str] = []
    for s in REGISTRY:
        host = s.hosts[0]
        url = f"https://{host}/"
        try:
            allowed = await robots.allowed(url)
        except Exception:
            allowed = None
        code: object = "-"
        if allowed:
            try:
                page = await fetcher.get(url)
                code = getattr(page, "status", None) or f"E:{page.kind}"
            except Exception as exc:
                code = type(exc).__name__[:6]
        flag = ""
        # Only a route that robots actually governs can drift against it. A
        # keyed API whose host carries a blanket Disallow is not drift -- see
        # Access in crawler/sources.py.
        if allowed is False and robots_governs(s) and s.access is not Access.BLOCKED:
            flag = "  <- registry expects a crawl route"
            drift.append(s.key)
        elif allowed is False and not robots_governs(s):
            flag = "  (robots blanket on API host; keyed route unaffected)"
        if allowed is True and s.access is Access.BLOCKED:
            flag = "  <- registry says blocked"
            drift.append(s.key)
        print(f"{s.label[:22]:22} {str(allowed):>8} {str(code):>6}  "
              f"{s.access.value}{flag}")

    await robots.aclose()
    await fetcher.aclose()
    print()
    if drift:
        print(f"DRIFT: {len(drift)} entries disagree with the live probe: "
              f"{', '.join(drift)}")
        print("The registry should be updated -- a site changed its policy.")
    else:
        print("No drift: every registry entry matches what the probe found.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", action="store_true",
                    help="re-check robots and HTTP against the live sites")
    args = ap.parse_args(argv)
    rc = status()
    if args.probe:
        rc |= asyncio.run(probe())
    return rc


if __name__ == "__main__":
    sys.exit(main())
