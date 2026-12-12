"""The orchestrator: worker pool, termination, and the validation tiers.

Everything here talks to the rest of the crawler through the Protocols in
`contracts.py`, so the in-memory frontier and the Mercator frontier, or the
HTTP fetcher and a fake one, are drop-in swaps. That is what lets stage 4's
simple design become stage 5's without touching this file.
"""

from __future__ import annotations

import asyncio
import json
import re
import signal
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crawler.contracts import (
    CrawlConfig,
    Extractor,
    Fetcher,
    FetchError,
    Frontier,
    Page,
    RateLimiter,
    Record,
    RobotsPolicy,
    Store,
)
from crawler.validate import ARTICLE_SPEC, SPECS, FieldSpec, ValidationReport


# --------------------------------------------------------------------------
# Enqueue priority
# --------------------------------------------------------------------------

# Navigation/listing surfaces: valuable for DISCOVERY, low value as content.
_LISTING_RE = re.compile(
    # NOTE: "index" is deliberately absent. It is a default FILENAME, not a
    # listing marker -- including it demoted every detail page on any site that
    # serves /slug/index.html, which is exactly how the books.toscrape detail
    # pages ended up in the listing band.
    r"/(?:category|categories|tag|tags|topic|topics|author|authors|archive|"
    r"archives|page|section|browse|collection)(?:/|$)"
    r"|/page[-/]\d+"
    r"|[?&](?:page|p|offset|start|per_page)=\d+",
    re.I,
)

# Leaf-content surfaces: a multi-word slug, or a slug carrying a numeric id.
_DETAIL_RE = re.compile(
    r"/[a-z0-9]+(?:-[a-z0-9]+){2,}(?:[_-]\d+)?(?:/|\.html?|$)"
    r"|/\d{4}/\d{2}/"
    r"|/(?:article|story|post|news|product|item|p)/[^/]+",
    re.I,
)


def url_priority(url: str) -> int:
    """Front-queue band for a discovered URL. Lower is more important.

    Why this exists: without it every discovered link shares one band, and a
    strict-FIFO frontier then spends the whole page budget on whatever the site
    happens to link first. On books.toscrape.com that is a 50-link category
    sidebar which precedes the product grid in document order -- so a 12-page
    crawl fetched twelve category pages and not one product page, and four of
    six spec fields came back null on every record. The extraction was fine;
    the crawl simply never saw a detail page.

    Bands: 0 leaf content, 1 unclassified, 2 listing/navigation. Listings are
    still crawled -- they are how detail pages are found -- just behind the
    content they lead to.
    """
    if _LISTING_RE.search(url):
        return 2
    if _DETAIL_RE.search(url):
        return 0
    return 1


@dataclass
class CrawlStats:
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    fetched: int = 0
    extracted: int = 0
    enqueued: int = 0
    duplicates: int = 0
    near_duplicates: int = 0
    robots_denied: int = 0
    trap_rejected: int = 0
    errors: Counter[str] = field(default_factory=Counter)
    statuses: Counter[int] = field(default_factory=Counter)
    bytes_text: int = 0
    verdict: str | None = None
    repairs: int = 0
    # Billable third-party fetches (Firecrawl). Stays 0 on the default
    # transport. Surfaced because a run that spends money must say so.
    credits: int = 0

    @property
    def elapsed(self) -> float:
        end = self.finished_at or datetime.now(timezone.utc)
        return (end - self.started_at).total_seconds()

    @property
    def pages_per_sec(self) -> float:
        return self.fetched / self.elapsed if self.elapsed > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "elapsed_s": round(self.elapsed, 2),
            "pages_per_sec": round(self.pages_per_sec, 2),
            "fetched": self.fetched,
            "extracted": self.extracted,
            "enqueued": self.enqueued,
            "duplicates": self.duplicates,
            "near_duplicates": self.near_duplicates,
            "robots_denied": self.robots_denied,
            "trap_rejected": self.trap_rejected,
            "statuses": {str(k): v for k, v in sorted(self.statuses.items())},
            "errors": dict(self.errors),
            "bytes_text": self.bytes_text,
            "verdict": self.verdict,
            "repairs": self.repairs,
            "credits": self.credits,
        }


class Crawler:
    def __init__(
        self,
        config: CrawlConfig,
        *,
        frontier: Frontier,
        fetcher: Fetcher,
        extractor: Extractor,
        store: Store | None = None,
        robots: RobotsPolicy | None = None,
        limiter: RateLimiter | None = None,
        spec: tuple[FieldSpec, ...] = ARTICLE_SPEC,
        simhash_index: Any | None = None,
        trap_check: Any | None = None,
        run_dir: Path | None = None,
        resume: bool = True,
    ) -> None:
        self.config = config
        self.frontier = frontier
        self.fetcher = fetcher
        self.extractor = extractor
        self.store = store
        self.robots = robots
        self.limiter = limiter
        self.simhash_index = simhash_index
        self.trap_check = trap_check
        self.resume = resume
        self.resumed_seen = 0
        self.resumed_queued = 0

        self.stats = CrawlStats()
        self.report = ValidationReport(
            spec,
            repair_null_rate=config.repair_null_rate,
            repair_min_pages=config.repair_min_pages,
        )

        self.run_id = self.stats.started_at.strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(run_dir or Path(config.run_dir) / self.run_id)

        # Per-host concurrency caps. The frontier already spaces requests to a
        # host over time; this is the second guard, bounding how many can be in
        # flight at once even if the schedule would allow more.
        self._host_sem: dict[str, asyncio.Semaphore] = {}
        self._stopping = False
        self._claimed = 0
        self._repair_samples: dict[str, list[str]] = defaultdict(list)
        self.repairs: list[Any] = []
        self.verdict: Any | None = None

    # -- helpers ----------------------------------------------------------

    def _host_of(self, url: str) -> str:
        from crawler.urls import host_of

        return host_of(url)

    def _sem(self, host: str) -> asyncio.Semaphore:
        sem = self._host_sem.get(host)
        if sem is None:
            sem = asyncio.Semaphore(self.config.per_host_concurrency)
            self._host_sem[host] = sem
        return sem

    def _log(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # -- resume -----------------------------------------------------------

    def _resume(self) -> tuple[int, int]:
        """Reload a previous run's progress so an interrupted crawl continues.

        Two halves, both required:

        * completed URLs are pre-marked in the frontier's `seen` set, so they
          are never refetched; and
        * `pending` frontier rows are re-enqueued, because that is the work
          that was still outstanding when the process died.

        Priority is RECOMPUTED rather than read back from the row. The store
        orders pending rows by `priority DESC`, but in this crawler a LOWER
        band means more important, so trusting the stored order would resume
        the least valuable work first.
        """
        if self.store is None or not self.resume:
            return 0, 0

        try:
            done = self.store.seen_urls()
        except Exception as exc:
            self._log(f"resume: could not read completed URLs ({exc}); starting fresh")
            return 0, 0

        seen = getattr(self.frontier, "seen", None)
        if seen is not None:
            for u in done:
                seen.add(u)

        queued = 0
        try:
            for url, depth in self.store.pending_frontier():
                if self.frontier.add(url, priority=url_priority(url), depth=depth):
                    queued += 1
        except Exception as exc:
            self._log(f"resume: could not re-enqueue pending work ({exc})")

        self.resumed_seen, self.resumed_queued = len(done), queued
        if done or queued:
            self._log(
                f"resume: {len(done)} URL(s) already done, {queued} re-queued"
            )
        return len(done), queued

    # -- seeding ----------------------------------------------------------

    async def seed(self) -> None:
        """Enqueue seeds, then expand any sitemaps.

        Sitemap URLs get a higher priority than discovered links: on a news
        site the sitemap is the authoritative, freshness-annotated list, so
        those pages are worth more than whatever a nav menu happens to link.
        """
        for url in self.config.seeds:
            if self.frontier.add(url, priority=0, depth=0):
                self.stats.enqueued += 1

        roots = list(self.config.sitemaps)
        if self.config.respect_robots and self.robots is not None:
            for seed in self.config.seeds:
                try:
                    roots.extend(await self.robots.sitemaps_for(seed))
                except Exception as exc:  # robots is advisory; never fatal
                    self._log(f"robots sitemap lookup failed for {seed}: {exc}")

        if not roots:
            return

        if self.config.respect_robots and self.robots is not None:
            allowed_roots = []
            for r in roots:
                try:
                    if await self.robots.allowed(r):
                        allowed_roots.append(r)
                except Exception:
                    pass
            if len(allowed_roots) != len(roots):
                self._log(
                    f"robots: {len(roots) - len(allowed_roots)} of {len(roots)} "
                    f"sitemap root(s) disallowed; skipping them"
                )
            roots = allowed_roots
            if not roots:
                return

        from crawler.sitemap import discover

        async def _fetch(u: str) -> str:
            # Sitemap fetches are subject to robots.txt like any other request.
            # Skipping this check meant a `Disallow: /` site still had its
            # sitemaps pulled -- WSJ disallows everything for non-allowlisted
            # crawlers, and we were fetching 10,000 sitemap URLs from it before
            # politely declining to fetch any page. A politeness layer that the
            # discovery path can walk around is not a politeness layer.
            if self.config.respect_robots and self.robots is not None:
                if not await self.robots.allowed(u):
                    raise PermissionError(f"robots.txt disallows {u}")
            if self.limiter is not None:
                await self.limiter.acquire(self._host_of(u))
            page = await self.fetcher.get(u)
            if isinstance(page, FetchError):
                raise RuntimeError(f"{page.kind}: {page.detail}")
            return page.text

        try:
            entries = await discover(_fetch, roots)
        except Exception as exc:
            self._log(f"sitemap discovery failed: {exc}")
            return

        self._log(f"sitemap discovery: {len(entries)} URLs from {len(roots)} root(s)")
        for entry in entries:
            # Sitemap entries are the site's own authoritative list, so a
            # listing-shaped sitemap URL still outranks a discovered one.
            if self.frontier.add(
                entry.loc, priority=min(1, url_priority(entry.loc)), depth=0
            ):
                self.stats.enqueued += 1

    # -- the per-URL pipeline --------------------------------------------

    async def _process(self, url: str, depth: int) -> None:
        # Claim a slot in the page budget BEFORE fetching. Checking it after
        # the fetch lets up to (concurrency - 1) extra requests through, which
        # the frontier's old admission cap happened to mask. There is no await
        # between the test and the increment, so under asyncio this is atomic
        # and `max_pages` becomes a hard ceiling rather than a soft one.
        if self._claimed >= self.config.max_pages:
            self._stopping = True
            return
        self._claimed += 1

        host = self._host_of(url)

        if self.config.respect_robots and self.robots is not None:
            try:
                if not await self.robots.allowed(url):
                    self.stats.robots_denied += 1
                    return
            except Exception as exc:
                # Fail closed: if we cannot establish the rules, do not fetch.
                self._log(f"robots check failed for {url}: {exc}; skipping")
                self.stats.robots_denied += 1
                return

        if self.trap_check is not None and self.trap_check(url):
            self.stats.trap_rejected += 1
            return

        if self.limiter is not None:
            await self.limiter.acquire(host)

        async with self._sem(host):
            result = await self.fetcher.get(url, depth=depth)

        if isinstance(result, FetchError):
            self.stats.errors[result.kind] += 1
            if self.store is not None:
                self.store.save_error(result)
            return

        page = result
        self.stats.fetched += 1
        self.stats.statuses[page.status] += 1
        self.stats.bytes_text += len(page.text)

        if self.limiter is not None:
            if page.status in (429, 503):
                retry_after = page.headers.get("retry-after")
                self.limiter.penalize(
                    host,
                    retry_after=float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else None,
                )
            elif page.ok:
                self.limiter.reward(host)

        if self.store is not None and hasattr(self.store, "save_page"):
            self.store.save_page(page)

        if not page.ok or not page.is_html:
            return

        # -- extract + Tier 1 validate -----------------------------------
        record = self.extractor.extract(page)
        flags = self.report.add(record)
        self.stats.extracted += 1

        # -- A5 near-duplicate suppression -------------------------------
        if self.simhash_index is not None:
            body = record.fields.get("body") or page.text
            from crawler.dedupe import simhash

            fp = simhash(body)
            record.simhash = fp
            existing = self.simhash_index.add(page.url, fp)
            if existing is not None and existing != page.url:
                self.stats.near_duplicates += 1
                record.flags.append(f"near_duplicate_of:{existing}")

        if self.store is not None:
            self.store.save_record(record)

        # -- Tier 3 trigger ----------------------------------------------
        if flags and len(self._repair_samples[host]) < 3:
            self._repair_samples[host].append(page.text[:20_000])
        if self.config.validate_agent and self.report.should_repair(host):
            self.report.mark_repair_triggered(host)
            asyncio.create_task(self._fire_repair(host), name=f"repair-{host}")

        # -- discover links ----------------------------------------------
        if depth >= self.config.max_depth:
            return

        from crawler.urls import in_scope, is_probably_binary, normalize

        seed_host = self._host_of(self.config.seeds[0]) if self.config.seeds else None
        newly: list[tuple[str, int, int]] = []
        for href in self.extractor.links(page):
            norm = normalize(page.final_url, href)
            if norm is None or is_probably_binary(norm):
                continue
            if not in_scope(
                norm,
                allowed_hosts=self.config.allowed_hosts,
                seed_host=seed_host,
                same_host_only=self.config.same_host_only,
            ):
                continue
            band = url_priority(norm)
            if self.frontier.add(norm, priority=band, depth=depth + 1):
                self.stats.enqueued += 1
                newly.append((norm, band, depth + 1))
            else:
                self.stats.duplicates += 1

        # One transaction for the whole page's links: a transaction per link
        # makes link extraction the slowest part of the crawl.
        if newly and self.store is not None and hasattr(self.store, "upsert_frontier_many"):
            try:
                self.store.upsert_frontier_many(newly)
            except Exception as exc:
                self._log(f"frontier persist failed: {exc}")

    async def _fire_repair(self, host: str) -> None:
        """Tier 3: extraction for this host collapsed. Ask for new selectors."""
        from crawler.agents import run_repair_agent

        hs = self.report.hosts.get(host)
        reason = (
            f"{hs.max_consecutive_failures} consecutive pages failed validation; "
            f"null rates {dict(hs.null_counts)} over {hs.pages} pages"
            if hs
            else "sustained validation failure"
        )
        self._log(f"TIER 3: extraction collapse on {host} -- spawning repair agent")
        verdict = await asyncio.to_thread(
            run_repair_agent,
            self.run_dir,
            host,
            reason=reason,
            html_samples=self._repair_samples.get(host, []),
            current_config={
                "spec_fields": [f.name for f in self.report.spec],
                "extractor": type(self.extractor).__name__,
            },
        )
        self.repairs.append(verdict)
        self.stats.repairs = len(self.repairs)
        self._log(f"TIER 3: repair proposal written to {verdict.path}")

    # -- workers ----------------------------------------------------------

    async def _worker(self, wid: int) -> None:
        while not self._stopping:
            try:
                item = await self.frontier.next()
            except asyncio.CancelledError:
                raise
            if item is None:
                return
            url, depth = item
            try:
                await self._process(url, depth)
            except asyncio.CancelledError:
                raise  # `finally` below still calls done() exactly once
            except Exception as exc:
                self.stats.errors["worker_exception"] += 1
                self._log(f"worker {wid} error on {url}: {type(exc).__name__}: {exc}")
            finally:
                # MUST run for every URL handed out, successes and failures
                # alike -- the in-flight counter is what termination (A13)
                # depends on, and a leaked one hangs the crawl forever.
                self.frontier.done(url)
                # Persist completion so a restart does not refetch it.
                if self.store is not None and hasattr(self.store, "mark_done"):
                    try:
                        self.store.mark_done(url)
                    except Exception:
                        pass

            if self._claimed >= self.config.max_pages:
                self._stopping = True
                return

    # -- entry point ------------------------------------------------------

    async def run(self) -> CrawlStats:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log(f"run {self.run_id} -> {self.run_dir}")

        self._resume()
        await self.seed()
        self._log(
            f"seeded {self.stats.enqueued} URL(s); "
            f"concurrency={self.config.concurrency} max_pages={self.config.max_pages}"
        )

        workers = [
            asyncio.create_task(self._worker(i), name=f"worker-{i}")
            for i in range(self.config.concurrency)
        ]
        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            self._stopping = True
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            self._log("interrupted -- flushing partial results")
        finally:
            self.stats.finished_at = datetime.now(timezone.utc)
            # Ask the transport what it spent. `getattr` rather than an
            # isinstance check so a future paid transport reports for free by
            # exposing the same attribute.
            self.stats.credits = int(getattr(self.fetcher, "credits_used", 0) or 0)
            await self._teardown()

        return self.stats

    async def _teardown(self) -> None:
        # Let any in-flight Tier 3 task finish before we tear down.
        pending = [t for t in asyncio.all_tasks() if t.get_name().startswith("repair")]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        try:
            await self.fetcher.aclose()
        except Exception:
            pass
        if self.robots is not None and hasattr(self.robots, "aclose"):
            try:
                await self.robots.aclose()
            except Exception:
                pass

        self.report.write(self.run_dir)
        (self.run_dir / "stats.json").write_text(
            json.dumps(self.stats.to_dict(), indent=2)
        )
        if self.store is not None:
            try:
                self.store.close()
            except Exception:
                pass

        self._log(
            f"fetched={self.stats.fetched} extracted={self.stats.extracted} "
            f"flagged={sum(h.flagged for h in self.report.hosts.values())} "
            f"{self.stats.pages_per_sec:.1f} pages/s"
        )

        # -- Tier 2: one agent review per crawl run ----------------------
        if not self.config.validate_agent:
            return
        if self.stats.extracted == 0:
            self._log("TIER 2: no records extracted -- skipping review")
            return

        from crawler.agents import run_validation_agent

        self._log("TIER 2: spawning validation agent over this run's records")
        verdict = await asyncio.to_thread(
            run_validation_agent,
            self.run_dir,
            spec_fields=[f.name for f in self.report.spec],
        )
        self.verdict = verdict
        self.stats.verdict = verdict.status
        self._log(
            f"TIER 2: {verdict.status} ({verdict.duration_s:.0f}s) -> {verdict.path}"
        )


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def build_crawler(
    config: CrawlConfig,
    *,
    mercator: bool = True,
    persist: bool = True,
    spec_name: str = "article",
    resume: bool = True,
    fetcher_kind: str = "http",
    firecrawl_max_credits: int | None = None,
    firecrawl_max_age_ms: int = 0,
    firecrawl_wait_ms: int = 0,
) -> Crawler:
    """Assemble a crawler from the real implementations."""
    from crawler.dedupe import SimHashIndex
    from crawler.fetcher import HttpFetcher
    from crawler.frontier import InMemoryFrontier, MercatorFrontier
    from crawler.parser import HtmlExtractor
    from crawler.politeness import HostRateLimiter
    from crawler.robots import Robots
    from crawler.store import SqliteStore
    from crawler.traps import TrapDetector
    from crawler.urls import host_of, in_scope

    # The fetcher is a transport choice and nothing more. Note what is NOT
    # swapped with it: robots.txt is evaluated below and the rate limiter is
    # acquired in the worker loop, both BEFORE `fetcher.get()` is called. A
    # URL the orchestrator declines is a URL no transport is asked for, which
    # is what makes delegating the fetch to a third party defensible -- see
    # `crawler/firecrawl.py` for the full argument.
    if fetcher_kind == "firecrawl":
        from crawler.firecrawl import FirecrawlFetcher

        fetcher: Fetcher = FirecrawlFetcher(
            config,
            max_credits=firecrawl_max_credits,
            max_age_ms=firecrawl_max_age_ms,
            wait_for_ms=firecrawl_wait_ms,
        )
    elif fetcher_kind == "http":
        fetcher = HttpFetcher(config)
    else:
        raise ValueError(
            f"unknown fetcher {fetcher_kind!r}; expected 'http' or 'firecrawl'"
        )
    # Robots keeps its own client on purpose: it must apply its own error
    # semantics (4xx => allow all, 5xx => deny all) and must not be subject
    # to the crawl's rate limiter, since it is one request per host.
    robots = Robots(config) if config.respect_robots else None
    limiter = HostRateLimiter(config)

    # A sitemap is a seed. Without this fallback a `--sitemap`-only run has
    # no seed host, `in_scope` has nothing to compare against, and it admits
    # every http(s) URL it finds -- so "crawl this sitemap" quietly means
    # "crawl the whole web". Observed against Apple Newsroom: the run left
    # the newsroom entirely and spent its budget on apps.apple.com,
    # icloud.com and support.apple.com, collecting four 403s on the way.
    _origin = (config.seeds[0] if config.seeds
               else config.sitemaps[0] if config.sitemaps else None)
    seed_host = host_of(_origin) if _origin else None

    def scope(url: str) -> bool:
        return in_scope(
            url,
            allowed_hosts=config.allowed_hosts,
            seed_host=seed_host,
            same_host_only=config.same_host_only,
        )

    if mercator:
        frontier: Frontier = MercatorFrontier(
            config, in_scope=scope, host_interval=limiter.interval
        )
    else:
        frontier = InMemoryFrontier(config, in_scope=scope)

    store = SqliteStore(config.db_path) if persist else None

    return Crawler(
        config,
        frontier=frontier,
        fetcher=fetcher,
        extractor=HtmlExtractor(),
        store=store,
        robots=robots,
        limiter=limiter,
        simhash_index=SimHashIndex(distance=config.simhash_distance),
        trap_check=TrapDetector(config),
        spec=SPECS.get(spec_name, ARTICLE_SPEC),
        resume=resume,
    )


async def crawl(config: CrawlConfig, **kw: Any) -> CrawlStats:
    crawler = build_crawler(config, **kw)
    loop = asyncio.get_running_loop()
    main = asyncio.current_task()

    # Ctrl-C cancels the task rather than killing the process, so `run`'s
    # teardown still writes validation.json and stats.json. A crawl that dies
    # at minute 38 of 40 should not lose its data.
    def _onint() -> None:
        print("\n^C -- stopping after in-flight requests", flush=True)
        if main is not None:
            main.cancel()

    try:
        loop.add_signal_handler(signal.SIGINT, _onint)
    except (NotImplementedError, RuntimeError):
        pass

    return await crawler.run()
