"""Research orchestration: a question in, a cited report out.

The shape of a run:

    intake  ->  brief  ->  plan  ->  execute  ->  validate  ->  report

`intake` happens in conversation (see `.claude/skills/research/SKILL.md`); this
module starts at the brief. The separation matters because the questions worth
asking depend on the question asked, which a human or a model is far better at
than a decision tree -- but everything after the brief should be deterministic
and inspectable, which is what lives here.

Two design positions worth stating, because they are what make this different
from "point a crawler at Google":

* **Route, don't scrape.** Each source is reached by its sanctioned path --
  official API where one exists, HTML crawl only where robots permits AND the
  server actually serves data. `crawler/sources.py` records what was measured
  rather than what the docs promise. A source needing credentials is reported
  as such; it is never worked around.

* **Breadth of evidence is part of the finding.** A plan records what it
  INTENDED to reach, so the report can say "4 of 12 sources returned nothing"
  instead of quietly presenting the 8 that worked as the whole picture.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from crawler.connectors.base import ConnectorResult, Finding
from crawler.sources import (
    Access,
    Authority,
    Source,
    available,
    present_keys,
    unavailable as unavailable_sources,
)

# --------------------------------------------------------------------------
# Brief
# --------------------------------------------------------------------------

BUDGETS: dict[str, dict[str, int]] = {
    "light": {"sources": 4, "pages": 50, "per_source": 15},
    "moderate": {"sources": 8, "pages": 150, "per_source": 25},
    "deep": {"sources": 15, "pages": 500, "per_source": 50},
}


@dataclass(slots=True)
class ResearchBrief:
    """The outcome of intake. Everything downstream is derived from this."""

    question: str
    entities: tuple[str, ...] = ()          # companies, people, tickers, CIKs
    geography: tuple[str, ...] = ()         # "London", "UK", "US"
    sectors: tuple[str, ...] = ()           # "AI", "fintech"
    timeframe: str = ""                     # free text, e.g. "last 18 months"
    since: str | None = None                # ISO date when the user pinned one
    want: tuple[str, ...] = ()              # "funding", "filings", "hiring", "patents", "policy", "news"
    budget: str = "deep"
    require_primary: bool = False           # drop non-primary findings entirely
    exclude_sources: tuple[str, ...] = ()
    include_sources: tuple[str, ...] = ()   # restrict to these keys when set
    notes: str = ""

    def __post_init__(self) -> None:
        if self.budget not in BUDGETS:
            self.budget = "deep"

    @property
    def limits(self) -> dict[str, int]:
        return BUDGETS[self.budget]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "entities": list(self.entities),
            "geography": list(self.geography),
            "sectors": list(self.sectors),
            "timeframe": self.timeframe,
            "since": self.since,
            "want": list(self.want),
            "budget": self.budget,
            "require_primary": self.require_primary,
            "exclude_sources": list(self.exclude_sources),
            "include_sources": list(self.include_sources),
            "notes": self.notes,
        }


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------

# Which sources serve which kind of question. A want with no mapped source is
# recorded as an uncovered intent rather than silently dropped.
WANT_SOURCES: dict[str, tuple[str, ...]] = {
    "filings": ("sec_edgar", "companies_house"),
    "financials": ("sec_edgar", "companies_house"),
    "funding": ("crunchbase", "dealroom", "pitchbook", "beauhurst", "companies_house"),
    "hiring": ("adzuna",),
    "patents": ("google_patents", "epo"),
    "policy": ("govuk", "boe", "ons"),
    "statistics": ("ons", "govuk"),
    "news": ("nyt", "ft", "wsj", "reuters"),
    "companies": ("companies_house", "sec_edgar", "crunchbase", "dealroom"),
}


@dataclass(slots=True)
class Task:
    """One intended retrieval."""

    source_key: str
    method: str                 # "search" | "company" | "financials" | "counts" | "patent"
    query: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    authority: Authority = Authority.UNKNOWN
    access: Access = Access.CRAWL


@dataclass(slots=True)
class ResearchPlan:
    brief: ResearchBrief
    tasks: list[Task] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    uncovered_wants: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "brief": self.brief.to_dict(),
            "tasks": [
                {"source": t.source_key, "method": t.method, "query": t.query,
                 "authority": t.authority.value, "access": t.access.value,
                 "kwargs": t.kwargs}
                for t in self.tasks
            ],
            "skipped": self.skipped,
            "uncovered_wants": self.uncovered_wants,
        }


# Sources whose index is keyed on the ENTITY (a company register, a filing
# archive). Here the entity name is the most selective term available.
_ENTITY_CENTRIC = frozenset({
    "sec_edgar", "companies_house", "crunchbase", "dealroom",
    "pitchbook", "beauhurst", "tracxn",
})

# Sources whose index is keyed on the TOPIC (policy, statistics, news). Here a
# company name is usually noise, and actively harmful: searching GOV.UK for
# "Apple artificial intelligence UK" returned "Trade with Japan" and "Helping
# farmers apply for funding" -- the entity term dragged the whole query
# off-topic. Topical sources get sector + geography instead.
_TOPIC_CENTRIC = frozenset({"govuk", "ons", "boe", "nyt", "ft", "wsj", "reuters"})

_STOPWORDS = frozenset({
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "has", "have", "had", "can", "could", "should",
    "would", "will", "in", "on", "of", "for", "to", "and", "or", "but",
    "about", "with", "from", "by", "at", "as", "any", "all", "some", "more",
    "most", "me", "my", "i", "you", "your", "it", "its", "their", "there",
    "show", "find", "tell", "give", "list", "get", "need", "want", "like",
    "latest", "current", "recent", "new",
})


def _content_words(text: str, limit: int = 8) -> list[str]:
    cleaned = "".join(ch if ch.isalnum() or ch in "-'" else " " for ch in text)
    out: list[str] = []
    for w in cleaned.split():
        if w.lower() in _STOPWORDS or len(w) < 2:
            continue
        if w.lower() not in {x.lower() for x in out}:
            out.append(w)
        if len(out) >= limit:
            break
    return out


def _query_for(brief: ResearchBrief, source_key: str | None = None) -> str:
    """Build a search string, weighted for the source being queried.

    Query construction is per-source because the same brief needs different
    terms depending on how the target indexes its content:

    * **entity-centric** (SEC, Companies House, the private-market platforms):
      lead with the entity -- it is the most selective term there is.
    * **topic-centric** (GOV.UK, ONS, news): lead with sector and geography and
      DROP the entity unless there is nothing else, because a company name in a
      policy search is noise that pulls in unrelated documents.
    * **unknown source**: the old global behaviour, entity first.

    The raw question is never used as the query -- a natural-language sentence
    makes a poor keyword query against all of these APIs. Its content words are
    the last-resort fallback.
    """
    entities = list(brief.entities)
    topical = [*brief.sectors, *brief.geography]

    if source_key in _TOPIC_CENTRIC:
        parts = topical or entities
    elif source_key in _ENTITY_CENTRIC:
        parts = entities or topical
    else:
        parts = [*entities, *topical]

    if not parts:
        parts = _content_words(brief.question)
    return " ".join(parts)


def build_plan(brief: ResearchBrief, *, keys: set[str] | None = None) -> ResearchPlan:
    """Decide what to reach, and record what is being left out and why."""
    keys = keys if keys is not None else present_keys()
    plan = ResearchPlan(brief=brief)

    reachable = {s.key: s for s in available(keys_present=keys)}
    blocked = {s.key: s for s in unavailable_sources(keys_present=keys)}

    wants = brief.want or ("policy", "filings", "news")

    wanted_keys: list[str] = []
    for want in wants:
        mapped = WANT_SOURCES.get(want, ())
        if not mapped:
            plan.uncovered_wants.append(want)
            continue
        hit = False
        for key in mapped:
            if brief.include_sources and key not in brief.include_sources:
                continue
            if key in brief.exclude_sources:
                continue
            if key in reachable:
                # Reachable is not the same as capable: a source that cannot
                # serve any method this brief needs does not cover the want,
                # and must not suppress it from `uncovered_wants`.
                if _methods_for(key, brief, brief.limits["per_source"]):
                    if key not in wanted_keys:
                        wanted_keys.append(key)
                    hit = True
                else:
                    plan.skipped.append({
                        "source": key, "label": reachable[key].label,
                        "want": want, "access": reachable[key].access.value,
                        "reason": (
                            f"reachable but cannot serve this request: "
                            f"{reachable[key].note.splitlines()[0][:110]}"
                            if reachable[key].note
                            else "reachable but supports no method this brief needs"
                        ),
                        "signup": reachable[key].signup,
                    })
            elif key in blocked:
                src = blocked[key]
                plan.skipped.append({
                    "source": key, "label": src.label, "want": want,
                    "access": src.access.value,
                    "reason": (
                        f"needs {src.env_key}" if src.env_key and
                        src.access is not Access.BLOCKED
                        else src.note or "no permitted route"
                    ),
                    "signup": src.signup,
                })
        if not hit:
            plan.uncovered_wants.append(want)

    if brief.require_primary:
        wanted_keys = [k for k in wanted_keys if reachable[k].authority.is_primary]

    # Best provenance first, and cap at the budget.
    wanted_keys.sort(key=lambda k: reachable[k].authority.rank)
    wanted_keys = wanted_keys[: brief.limits["sources"]]

    per = brief.limits["per_source"]
    for key in wanted_keys:
        src = reachable[key]
        for method, kwargs in _methods_for(key, brief, per):
            plan.tasks.append(Task(
                source_key=key, method=method,
                query=_query_for(brief, key), kwargs=kwargs,
                authority=src.authority, access=src.access,
            ))

    # Deduplicate uncovered wants while preserving order.
    seen: set[str] = set()
    plan.uncovered_wants = [
        w for w in plan.uncovered_wants if not (w in seen or seen.add(w))
    ]
    return plan


def _looks_like_patent(value: str) -> bool:
    """A publication number such as US11000000B2, EP1234567A1, WO2020/123456."""
    return bool(re.match(r"^[A-Z]{2}\s?[\d/]{4,}[A-Z]?\d?$", value.strip(), re.I))


def _methods_for(
    key: str, brief: ResearchBrief, per: int
) -> list[tuple[str, dict[str, Any]]]:
    """Which calls to make against one source, given the brief."""
    out: list[tuple[str, dict[str, Any]]] = []
    lim = {"limit": per}

    if key == "sec_edgar":
        if brief.entities:
            for e in brief.entities[:3]:
                out.append(("company", {**lim, "name": e}))
                if {"financials", "filings"} & set(brief.want):
                    out.append(("financials", {"name": e}))
        else:
            out.append(("search", lim))
    elif key == "companies_house":
        if brief.entities:
            for e in brief.entities[:3]:
                out.append(("search", {**lim, "entity": e}))
        else:
            out.append(("search", lim))
    elif key == "adzuna":
        where = brief.geography[0] if brief.geography else None
        out.append(("counts", {"where": where}))
        out.append(("search", {**lim, "where": where}))
    elif key == "google_patents":
        # Lookup only -- robots denies every search path here. Only usable when
        # the brief names something that looks like a patent number.
        for e in brief.entities[:3]:
            if _looks_like_patent(e):
                out.append(("patent", {"name": e}))
    elif key == "nyt":
        out.append(("search", {**lim, "begin_date": brief.since}))
    else:
        out.append(("search", lim))
    return out


# --------------------------------------------------------------------------
# Execute
# --------------------------------------------------------------------------


def _connector_for(key: str, archive: Any = None):
    """Lazily construct a connector. Returns None when not implemented yet.

    Lazy and forgiving on purpose: this module must remain importable and a run
    must remain possible while individual connectors are still being written or
    when one has a broken dependency.
    """
    try:
        if key == "sec_edgar":
            from crawler.connectors.sec import SecConnector

            return SecConnector()
        if key in ("govuk",):
            from crawler.connectors.govuk import GovUkConnector

            return GovUkConnector()
        if key in ("ons",):
            from crawler.connectors.govuk import OnsConnector

            return OnsConnector()
        if key == "companies_house":
            from crawler.connectors.keyed import CompaniesHouseConnector

            return CompaniesHouseConnector()
        if key == "nyt":
            from crawler.connectors.keyed import NytConnector

            return NytConnector()
        if key == "adzuna":
            from crawler.connectors.keyed import AdzunaConnector

            return AdzunaConnector()
        if key == "epo":
            from crawler.connectors.keyed import EpoOpsConnector

            return EpoOpsConnector()
        if key == "google_patents":
            from crawler.connectors.patents import GooglePatentsConnector

            return GooglePatentsConnector()

        # Any remaining CRAWL-route source goes through the generic bridge to
        # the crawler, so a registry entry marked crawlable is actually usable
        # instead of reporting "connector not available".
        from crawler.sources import Access, BY_KEY

        src = BY_KEY.get(key)
        if src is not None and src.access is Access.CRAWL:
            from crawler.connectors.crawl import CrawlConnector

            return CrawlConnector(src, archive=archive)
    except Exception:
        return None
    return None


async def _run_task(conn: Any, task: Task) -> ConnectorResult:
    """Dispatch one task, converting any failure into a result."""
    started = time.monotonic()
    try:
        kwargs = dict(task.kwargs)
        name = kwargs.pop("name", None)
        entity = kwargs.pop("entity", None)
        method = getattr(conn, task.method, None)
        if method is None:
            return ConnectorResult(
                task.source_key, False,
                reason=f"connector has no method {task.method!r}",
            )
        arg = name or entity or task.query
        res = await method(arg, **kwargs)
        if not isinstance(res, ConnectorResult):
            return ConnectorResult(
                task.source_key, False,
                reason=f"{task.method} returned {type(res).__name__}, not ConnectorResult",
            )
        res.elapsed_s = time.monotonic() - started
        return res
    except Exception as exc:
        return ConnectorResult(
            task.source_key, False,
            reason=f"{type(exc).__name__}: {exc}",
            elapsed_s=time.monotonic() - started,
        )


async def execute(
    plan: ResearchPlan, *, concurrency: int = 4, archive: Any = None
) -> list[ConnectorResult]:
    """Run every task, grouping by source so one connector is reused.

    Tasks for DIFFERENT sources run concurrently; tasks for the SAME source run
    sequentially through one connector, so each source's own rate limit is
    respected rather than multiplied by the task count.
    """
    by_source: dict[str, list[Task]] = {}
    for t in plan.tasks:
        by_source.setdefault(t.source_key, []).append(t)

    sem = asyncio.Semaphore(concurrency)
    results: list[ConnectorResult] = []

    async def run_source(key: str, tasks: list[Task]) -> list[ConnectorResult]:
        async with sem:
            conn = _connector_for(key, archive=archive)
            if conn is None:
                return [ConnectorResult(
                    key, False, reason="connector not available in this build",
                )]
            out: list[ConnectorResult] = []
            try:
                for t in tasks:
                    out.append(await _run_task(conn, t))
            finally:
                try:
                    await conn.aclose()
                except Exception:
                    pass
            return out

    gathered = await asyncio.gather(
        *(run_source(k, v) for k, v in by_source.items()), return_exceptions=True
    )
    for g in gathered:
        if isinstance(g, BaseException):
            results.append(ConnectorResult("unknown", False, reason=str(g)))
        else:
            results.extend(g)

    # Surface planned-but-skipped sources as explicit failed results, so the
    # report's reachability table shows the full intended breadth rather than
    # only what happened to be tried.
    for s in plan.skipped:
        results.append(ConnectorResult(
            s["source"], False, reason=s["reason"],
            needs_key=s["reason"].removeprefix("needs ").strip()
            if s["reason"].startswith("needs ") else "",
            signup=s.get("signup", ""),
        ))
    return results


def collect_findings(
    results: Sequence[ConnectorResult], *, require_primary: bool = False
) -> list[Finding]:
    out: list[Finding] = []
    for r in results:
        if not r.ok:
            continue
        for f in r.findings:
            if require_primary and not f.is_primary:
                continue
            out.append(f)
    return out


# --------------------------------------------------------------------------
# Whole run
# --------------------------------------------------------------------------


async def run_research(
    brief: ResearchBrief,
    *,
    run_dir: Path | None = None,
    concurrency: int = 4,
    archive: bool = True,
    archive_max_mb: float = 64.0,
) -> dict[str, Any]:
    """Plan, execute and write a report. Returns the paths and a summary."""
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(run_dir or Path("runs") / f"research-{run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)

    plan = build_plan(brief)
    (run_dir / "plan.json").write_text(
        __import__("json").dumps(plan.to_dict(), indent=2, default=str)
    )

    from crawler.archive import Archive

    evidence = Archive(run_dir, enabled=archive, max_total_mb=archive_max_mb)
    results = await execute(plan, concurrency=concurrency, archive=evidence)

    from crawler.report import RunSummary, dedupe_findings, write

    findings = dedupe_findings(
        collect_findings(results, require_primary=brief.require_primary)
    )
    # Fold the deduped set back so the report renders from one list.
    for r in results:
        r.findings = [f for f in r.findings if f in findings] if r.ok else r.findings

    # Index the findings the report will actually show, not every finding
    # fetched: an entry for a deduped-away duplicate would point the reader at
    # a claim the report does not make.
    evidence.record_all(findings)
    evidence_index = evidence.write()

    summary = RunSummary(
        question=brief.question,
        brief=brief.to_dict(),
        results=list(results),
        started_at=started,
        finished_at=datetime.now(timezone.utc),
    )
    paths = write(summary, run_dir)
    return {
        "run_dir": run_dir,
        "paths": paths,
        "plan": plan,
        "results": results,
        "findings": findings,
        "evidence": evidence.summary(),
        "evidence_index": evidence_index,
    }
