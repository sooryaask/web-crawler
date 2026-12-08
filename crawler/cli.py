"""Command-line entry point.

    python -m crawler.cli https://books.toscrape.com --max-pages 50
    python -m crawler.cli --sitemap https://www.apple.com/newsroom/sitemap.xml
    python -m crawler.cli https://www.wsj.com/ --max-pages 5    # robots: 0 pages
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from crawler.contracts import USER_AGENT, CrawlConfig
from crawler.urls import host_of


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crawler",
        description="A polite, resumable async web crawler.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("seeds", nargs="*", help="seed URL(s)")
    p.add_argument("--sitemap", action="append", default=[],
                   help="sitemap URL to expand (repeatable)")

    scope = p.add_argument_group("scope")
    scope.add_argument("--max-pages", type=int, default=100)
    scope.add_argument("--max-depth", type=int, default=5)
    scope.add_argument("--max-pages-per-host", type=int, default=10_000)
    scope.add_argument("--allow-host", action="append", default=[],
                       help="additional in-scope host (repeatable)")
    scope.add_argument("--cross-host", action="store_true",
                       help="follow links off the seed host")

    pol = p.add_argument_group("politeness")
    pol.add_argument("--concurrency", type=int, default=8)
    pol.add_argument("--per-host-concurrency", type=int, default=1)
    pol.add_argument("--delay", type=float, default=1.0,
                     help="minimum seconds between requests to one host")
    pol.add_argument("--ignore-robots", action="store_true",
                     help="do not honour robots.txt (impolite; off by default)")
    pol.add_argument("--user-agent", default=USER_AGENT)

    fc = p.add_argument_group("fetcher")
    fc.add_argument("--fetcher", choices=("http", "firecrawl"), default="http",
                    help="transport. 'firecrawl' renders JavaScript and parses "
                         "PDFs via the Firecrawl API, and COSTS CREDITS "
                         "(one per page). robots.txt and politeness stay local "
                         "either way")
    fc.add_argument("--firecrawl-max-credits", type=int, default=None,
                    metavar="N",
                    help="stop the crawl after N billed Firecrawl scrapes")
    fc.add_argument("--firecrawl-max-age", type=int, default=0, metavar="MS",
                    help="accept a Firecrawl cached body up to MS old. 0 forces "
                         "a fresh fetch; Firecrawl's own default is 2 days, "
                         "which would make fetched_at a lie")
    fc.add_argument("--firecrawl-wait", type=int, default=0, metavar="MS",
                    help="extra settle time after load, for slow SPAs")

    net = p.add_argument_group("network")
    net.add_argument("--timeout", type=float, default=20.0)
    net.add_argument("--max-retries", type=int, default=3)
    net.add_argument("--max-body-mb", type=float, default=5.0)

    out = p.add_argument_group("output")
    out.add_argument("--db", default="crawl.db")
    out.add_argument("--run-dir", default="runs")
    out.add_argument("--no-validate-agent", action="store_true",
                     help="skip the Tier 2 per-run validation subagent")
    out.add_argument("--no-persist", action="store_true",
                     help="do not write SQLite (no resume)")
    out.add_argument("--fresh", action="store_true",
                     help="ignore a previous run in the DB and start over")
    out.add_argument("--simple-frontier", action="store_true",
                     help="use the plain BFS frontier instead of Mercator")
    out.add_argument("--json", action="store_true",
                     help="print final stats as JSON")
    out.add_argument("--spec", choices=("article", "product", "generic"),
                     default="article",
                     help="which field spec defines a correctly extracted "
                          "record; a mismatched spec yields false positives")
    return p


def config_from_args(args: argparse.Namespace) -> CrawlConfig:
    hosts = {host_of(s) for s in args.seeds if s}
    hosts.update(h.lower() for h in args.allow_host)
    hosts.discard("")

    return CrawlConfig(
        seeds=tuple(args.seeds),
        sitemaps=tuple(args.sitemap),
        allowed_hosts=frozenset(hosts),
        same_host_only=not args.cross_host,
        max_depth=args.max_depth,
        max_pages=args.max_pages,
        max_pages_per_host=args.max_pages_per_host,
        concurrency=args.concurrency,
        per_host_concurrency=args.per_host_concurrency,
        min_host_interval=args.delay,
        respect_robots=not args.ignore_robots,
        user_agent=args.user_agent,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_body_bytes=int(args.max_body_mb * 1024 * 1024),
        validate_agent=not args.no_validate_agent,
        db_path=args.db,
        run_dir=args.run_dir,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.seeds and not args.sitemap:
        print("error: give at least one seed URL or --sitemap", file=sys.stderr)
        return 2

    config = config_from_args(args)
    if args.ignore_robots:
        print("WARNING: --ignore-robots set. You are responsible for the "
              "consequences; most sites consider this abuse.", file=sys.stderr)

    from crawler.crawl import crawl

    stats = asyncio.run(
        crawl(
            config,
            mercator=not args.simple_frontier,
            persist=not args.no_persist,
            spec_name=args.spec,
            resume=not args.fresh,
            fetcher_kind=args.fetcher,
            firecrawl_max_credits=args.firecrawl_max_credits,
            firecrawl_max_age_ms=args.firecrawl_max_age,
            firecrawl_wait_ms=args.firecrawl_wait,
        )
    )

    if args.json:
        print(json.dumps(stats.to_dict(), indent=2))
    else:
        d = stats.to_dict()
        print()
        print(f"  fetched        {d['fetched']}")
        print(f"  extracted      {d['extracted']}")
        print(f"  enqueued       {d['enqueued']}")
        print(f"  duplicates     {d['duplicates']}")
        print(f"  near-dupes     {d['near_duplicates']}")
        print(f"  robots denied  {d['robots_denied']}")
        print(f"  traps rejected {d['trap_rejected']}")
        print(f"  statuses       {d['statuses']}")
        print(f"  errors         {d['errors']}")
        print(f"  elapsed        {d['elapsed_s']}s  ({d['pages_per_sec']} pages/s)")
        if d.get("credits"):
            print(f"  firecrawl      {d['credits']} credits billed")

    # Exit non-zero when the Tier 2 reviewer says extraction is broken, so this
    # can gate a pipeline. A reviewer that could not RUN is not a gate.
    if stats.verdict:
        print(f"  tier2 verdict  {stats.verdict}")
    # Non-zero only when the reviewer says extraction is broken, so this can
    # gate a pipeline. A reviewer that could not RUN (SKIPPED/ERROR) is an
    # infrastructure problem, not an extraction failure, so it is not a gate.
    return 1 if stats.verdict == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
