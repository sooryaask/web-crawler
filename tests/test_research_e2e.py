"""End-to-end research pipeline: brief -> plan -> execute -> report.

Fake connectors, real planner, real report renderer. This is the test that
proves the pieces COMPOSE, and specifically that the honesty properties survive
the whole pipeline rather than only holding inside one module:

  * an unreachable source still appears in the finished report
  * a primary source wins dedupe against the outlet that reported on it
  * gaps become caveats instead of vanishing
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crawler.connectors.base import ConnectorResult, Finding
from crawler.research import ResearchBrief, build_plan, collect_findings, execute
from crawler.sources import Authority

pytest.importorskip("crawler.report", reason="report layer not present yet")

from crawler.report import RunSummary, dedupe_findings, render, write  # noqa: E402


def finding(key, authority, url, title, published=None, **fields):
    return Finding(source_key=key, authority=authority, url=url, title=title,
                   published=published, summary=f"summary of {title}",
                   fields=dict(fields))


class _Conn:
    """A connector that returns a scripted result."""

    def __init__(self, key, findings=(), ok=True, reason=""):
        self.key, self._f, self._ok, self._reason = key, list(findings), ok, reason
        self.closed = False

    async def search(self, query, **kw):
        return ConnectorResult(self.key, self._ok, findings=list(self._f),
                               reason=self._reason)

    company = financials = counts = search

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_full_pipeline_produces_a_cited_report(tmp_path, monkeypatch):
    scripted = {
        "sec_edgar": _Conn("sec_edgar", [
            finding("sec_edgar", Authority.PRIMARY_FILING,
                    "https://www.sec.gov/Archives/edgar/data/320193/x.htm",
                    "Apple Inc. 10-K", "2026-09-26", form="10-K"),
        ]),
        "govuk": _Conn("govuk", [
            finding("govuk", Authority.PRIMARY_GOV,
                    "https://www.gov.uk/government/statistics/ai-sector-study",
                    "AI Sector Study 2026", "2026-06-01"),
        ]),
    }
    monkeypatch.setattr("crawler.research._connector_for",
                        lambda k, archive=None: scripted.get(k, _Conn(k, ok=False,
                                                        reason="not wired")))

    brief = ResearchBrief(
        question="How large is the UK AI sector and what did Apple file?",
        entities=("Apple",), geography=("UK",),
        want=("policy", "filings", "news", "funding"), budget="deep",
    )
    plan = build_plan(brief, keys=set())
    results = await execute(plan)

    summary = RunSummary(question=brief.question, brief=brief.to_dict(),
                         results=list(results))
    md = _unescaped(render(summary))

    # the findings are present and cited
    assert "AI Sector Study 2026" in md
    assert "https://www.gov.uk/government/statistics/ai-sector-study" in md

    # and so is what could NOT be reached -- the property that matters
    assert "wsj" in md.lower() or "Wall Street Journal" in md
    assert "CRUNCHBASE_KEY" in md or "crunchbase" in md.lower()

    paths = write(summary, tmp_path)
    assert paths and all(Path(p).exists() for p in paths.values())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["question"] == brief.question


@pytest.mark.asyncio
async def test_unreachable_sources_survive_into_the_report(tmp_path, monkeypatch):
    """A gap that disappears between plan and report is a silent lie."""
    monkeypatch.setattr("crawler.research._connector_for", lambda k, archive=None: None)
    brief = ResearchBrief("q", want=("funding", "news", "hiring"))
    plan = build_plan(brief, keys=set())
    results = await execute(plan)

    planned_and_skipped = {s["source"] for s in plan.skipped}
    reported = {r.source_key for r in results}
    assert planned_and_skipped <= reported, (
        f"lost between plan and results: {planned_and_skipped - reported}"
    )

    md = _unescaped(render(RunSummary(question="q", brief=brief.to_dict(),
                                      results=list(results)))).lower()

    # Assert on the registry LABEL, not the key. The report renders human
    # labels ("Wall Street Journal"), which is the right choice for a reader --
    # an earlier version of this test looked for the bare key "wsj" and failed
    # on correct output.
    from crawler.sources import BY_KEY

    missing = [
        k for k in sorted(planned_and_skipped)
        if BY_KEY[k].label.lower().split(" (")[0] not in md and k not in md
    ]
    assert not missing, f"skipped sources absent from the report: {missing}"


def test_primary_source_wins_dedupe_against_the_outlet_reporting_it():
    """The point of authority ranking: cite the filing, not the write-up."""
    same_story = "Apple reports record quarterly revenue"
    kept = dedupe_findings([
        finding("nyt", Authority.VERIFIED_NEWS, "https://nytimes.com/a", same_story),
        finding("sec_edgar", Authority.PRIMARY_FILING, "https://sec.gov/b",
                same_story + " "),
    ])
    assert len(kept) == 1
    assert kept[0].source_key == "sec_edgar", (
        "the primary filing must survive, not the newspaper"
    )


def _unescaped(md: str) -> str:
    """Strip markdown escaping so assertions can match plain identifiers.

    The renderer escapes `_` (correctly -- an unescaped underscore in a table
    cell becomes italics and a `|` destroys the table outright), so a literal
    search for an env var name like CRUNCHBASE_KEY will not match the rendered
    CRUNCHBASE\\_KEY.
    """
    return md.replace("\\_", "_").replace("\\|", "|").replace("\\*", "*")


def test_zero_findings_still_renders_an_honest_report():
    brief = ResearchBrief("q", want=("funding",))
    results = [ConnectorResult("crunchbase", False, reason="needs CRUNCHBASE_KEY",
                               needs_key="CRUNCHBASE_KEY",
                               signup="https://data.crunchbase.com/docs")]
    md = _unescaped(render(RunSummary(question="q", brief=brief.to_dict(),
                                      results=results)))
    assert "CRUNCHBASE_KEY" in md
    assert "data.crunchbase.com" in md, "must say where to get the key"
    assert len(md) > 100, "an empty-result report must still explain itself"
