"""Research planning and execution.

The behaviour under test that matters most is the HONESTY of the plan: what it
intends to reach, what it is skipping, and what the brief asked for that nothing
can answer. A planner that quietly drops an unreachable source produces a report
whose gaps are invisible, which is worse than no report.
"""

from __future__ import annotations

import asyncio

import pytest

from crawler.connectors.base import ConnectorResult, Finding
from crawler.research import (
    BUDGETS,
    ResearchBrief,
    Task,
    _query_for,
    build_plan,
    collect_findings,
    execute,
)
from crawler.sources import Access, Authority

ALL_FREE = {"COMPANIES_HOUSE_KEY", "ADZUNA_APP_KEY", "NYT_API_KEY", "EPO_OPS_KEY"}


# -- brief ---------------------------------------------------------------

def test_budget_defaults_and_fallback():
    assert ResearchBrief("q").budget == "deep"
    assert ResearchBrief("q", budget="nonsense").budget == "deep"
    assert ResearchBrief("q", budget="light").limits == BUDGETS["light"]


def test_brief_round_trips_to_dict():
    b = ResearchBrief("q", entities=("Apple",), want=("filings",), budget="light")
    d = b.to_dict()
    assert d["entities"] == ["Apple"] and d["want"] == ["filings"]
    assert d["budget"] == "light"


# -- query construction --------------------------------------------------

def test_query_prefers_entities_then_sectors_then_geography():
    q = _query_for(ResearchBrief(
        "anything", entities=("Monzo",), sectors=("fintech",), geography=("London",)))
    assert q.split() == ["Monzo", "fintech", "London"]


def test_query_falls_back_to_content_words_not_the_whole_sentence():
    """A natural-language sentence is a poor keyword query for these APIs."""
    q = _query_for(ResearchBrief("What are the biggest AI startups in London?"))
    low = q.lower()
    for stop in ("what", "are", "the", "in"):
        assert stop not in low.split()
    assert "ai" in low or "startups" in low


# -- planning ------------------------------------------------------------

def test_plan_records_skipped_sources_with_actionable_reasons():
    """The whole point: an unreachable source is reported, not dropped."""
    plan = build_plan(
        ResearchBrief("q", want=("funding", "hiring", "news")), keys=set())
    assert plan.skipped, "nothing recorded as skipped"
    for s in plan.skipped:
        assert s["reason"], f"no reason for {s['source']}"
        assert s["source"] and s["label"]
    keyed = [s for s in plan.skipped if s["reason"].startswith("needs ")]
    assert keyed, "no missing-credential skips surfaced"
    assert all(s["signup"] for s in keyed), "a key-needed skip must say where to get one"


def test_uncovered_wants_are_surfaced():
    plan = build_plan(ResearchBrief("q", want=("hiring",)), keys=set())
    assert "hiring" in plan.uncovered_wants


def test_uncovered_wants_are_deduplicated():
    plan = build_plan(
        ResearchBrief("q", want=("hiring", "hiring", "funding")), keys=set())
    assert plan.uncovered_wants.count("hiring") == 1


def test_unknown_want_is_uncovered_not_silently_ignored():
    plan = build_plan(ResearchBrief("q", want=("telepathy",)), keys=set())
    assert "telepathy" in plan.uncovered_wants
    assert not plan.tasks


def test_keys_unlock_sources():
    """Adzuna needs BOTH of its variables, so one is not enough.

    Before this was enforced, `available()` marked the source usable on the key
    alone and the request then failed with HTTP 400 -- spending a call to
    discover something already knowable.
    """
    without = build_plan(ResearchBrief("q", want=("hiring",)), keys=set())
    assert not without.tasks

    partial = build_plan(
        ResearchBrief("q", want=("hiring",)), keys={"ADZUNA_APP_KEY"})
    assert not partial.tasks, "a partially credentialled source is not available"
    assert "hiring" in partial.uncovered_wants

    full = build_plan(
        ResearchBrief("q", want=("hiring",)),
        keys={"ADZUNA_APP_KEY", "ADZUNA_APP_ID"})
    assert any(t.source_key == "adzuna" for t in full.tasks)
    assert "hiring" not in full.uncovered_wants


def test_blocked_sources_are_never_planned_even_with_a_key():
    """WSJ/Reuters/Tracxn/LinkedIn have no permitted route. A credential must
    not create one."""
    plan = build_plan(
        ResearchBrief("q", want=("news", "funding")),
        keys=ALL_FREE | {"TRACXN_KEY"},
    )
    planned = {t.source_key for t in plan.tasks}
    for blocked in ("wsj", "reuters", "tracxn", "linkedin"):
        assert blocked not in planned, f"{blocked} must never be planned"


def test_linkedin_is_absent_from_every_plan():
    for want in ("hiring", "companies", "funding", "news"):
        plan = build_plan(ResearchBrief("q", want=(want,)), keys=ALL_FREE)
        assert "linkedin" not in {t.source_key for t in plan.tasks}


def test_primary_first_ordering():
    plan = build_plan(
        ResearchBrief("q", want=("filings", "news", "funding"), budget="deep"),
        keys=ALL_FREE)
    ranks = [t.authority.rank for t in plan.tasks]
    assert ranks == sorted(ranks), "sources must be ordered best-provenance-first"


def test_require_primary_drops_non_primary_sources():
    plan = build_plan(
        ResearchBrief("q", want=("news", "hiring"), require_primary=True),
        keys=ALL_FREE)
    assert all(t.authority.is_primary for t in plan.tasks)


def test_budget_caps_source_count():
    light = build_plan(
        ResearchBrief("q", want=tuple(["filings", "news", "patents", "policy",
                                       "hiring", "funding", "statistics"]),
                      budget="light"),
        keys=ALL_FREE)
    assert len({t.source_key for t in light.tasks}) <= BUDGETS["light"]["sources"]


def test_exclude_and_include_source_filters():
    ex = build_plan(
        ResearchBrief("q", want=("filings",), exclude_sources=("sec_edgar",)),
        keys=ALL_FREE)
    assert "sec_edgar" not in {t.source_key for t in ex.tasks}

    inc = build_plan(
        ResearchBrief("q", want=("filings",), include_sources=("sec_edgar",)),
        keys=ALL_FREE)
    assert {t.source_key for t in inc.tasks} <= {"sec_edgar"}


def test_entities_drive_company_lookups_not_blind_search():
    plan = build_plan(
        ResearchBrief("q", entities=("Apple",), want=("filings", "financials")),
        keys=ALL_FREE)
    sec = [t for t in plan.tasks if t.source_key == "sec_edgar"]
    assert any(t.method == "company" for t in sec)
    assert any(t.method == "financials" for t in sec)


def test_plan_serializes():
    plan = build_plan(ResearchBrief("q", want=("filings",)), keys=ALL_FREE)
    d = plan.to_dict()
    assert "brief" in d and "tasks" in d and "skipped" in d
    import json
    json.loads(json.dumps(d, default=str))


# -- execution -----------------------------------------------------------

class _FakeConn:
    def __init__(self, key="x", *, raises=False, bad_return=False, n=2):
        self.source = None
        self.key, self.raises, self.bad_return, self.n = key, raises, bad_return, n
        self.calls: list[str] = []
        self.closed = False

    async def search(self, query, **kw):
        self.calls.append(f"search:{query}")
        if self.raises:
            raise RuntimeError("connector exploded")
        if self.bad_return:
            return {"not": "a result"}
        return ConnectorResult(self.key, True, findings=[
            Finding(self.key, Authority.PRIMARY_GOV, f"https://x/{i}", f"t{i}")
            for i in range(self.n)
        ])

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_execute_collects_results_and_closes_connectors(monkeypatch):
    conn = _FakeConn("govuk")
    monkeypatch.setattr("crawler.research._connector_for", lambda k, archive=None: conn)
    plan = build_plan(ResearchBrief("q", want=("policy",)), keys=set())
    results = await execute(plan)
    assert any(r.ok and r.count == 2 for r in results)
    assert conn.closed, "connector must be closed even on success"


@pytest.mark.asyncio
async def test_a_raising_connector_does_not_sink_the_run(monkeypatch):
    """One source being broken must not lose the other eleven."""
    monkeypatch.setattr("crawler.research._connector_for",
                        lambda k, archive=None: _FakeConn(k, raises=True))
    plan = build_plan(ResearchBrief("q", want=("policy",)), keys=set())
    results = await execute(plan)
    assert results and all(not r.ok for r in results if r.source_key == "govuk")
    bad = [r for r in results if "exploded" in r.reason]
    assert bad, "the exception must be captured as a reason"


@pytest.mark.asyncio
async def test_connector_returning_the_wrong_type_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.setattr("crawler.research._connector_for",
                        lambda k, archive=None: _FakeConn(k, bad_return=True))
    plan = build_plan(ResearchBrief("q", want=("policy",)), keys=set())
    results = await execute(plan)
    assert any("not ConnectorResult" in r.reason for r in results)


@pytest.mark.asyncio
async def test_missing_connector_is_reported(monkeypatch):
    monkeypatch.setattr("crawler.research._connector_for", lambda k, archive=None: None)
    plan = build_plan(ResearchBrief("q", want=("policy",)), keys=set())
    results = await execute(plan)
    assert any("not available" in r.reason for r in results)


@pytest.mark.asyncio
async def test_skipped_sources_appear_in_results_for_the_reachability_table(monkeypatch):
    """The report needs the full intended breadth, not just what was tried."""
    monkeypatch.setattr("crawler.research._connector_for", lambda k, archive=None: _FakeConn(k))
    plan = build_plan(ResearchBrief("q", want=("funding", "news")), keys=set())
    results = await execute(plan)
    keys = {r.source_key for r in results}
    assert "wsj" in keys or "crunchbase" in keys, (
        "planned-but-skipped sources must surface as failed results"
    )


# -- collection ----------------------------------------------------------

def test_collect_findings_skips_failed_results():
    ok = ConnectorResult("a", True, findings=[
        Finding("a", Authority.PRIMARY_GOV, "https://a", "t")])
    bad = ConnectorResult("b", False, findings=[
        Finding("b", Authority.PRIMARY_GOV, "https://b", "t")], reason="nope")
    got = collect_findings([ok, bad])
    assert [f.source_key for f in got] == ["a"]


def test_collect_findings_require_primary_filters_by_tier():
    res = ConnectorResult("m", True, findings=[
        Finding("m", Authority.PRIMARY_GOV, "https://a", "primary"),
        Finding("m", Authority.MARKET_DATA, "https://b", "secondary"),
    ])
    assert len(collect_findings([res])) == 2
    only = collect_findings([res], require_primary=True)
    assert [f.title for f in only] == ["primary"]


# -- reachable is not the same as capable --------------------------------

from crawler.research import _looks_like_patent  # noqa: E402


@pytest.mark.parametrize("value,expect", [
    ("US11000000B2", True), ("EP1234567A1", True), ("WO2020/123456", True),
    ("Apple", False), ("Monzo Bank", False), ("", False),
])
def test_patent_number_detection(value, expect):
    assert _looks_like_patent(value) is expect


def test_a_reachable_but_incapable_source_does_not_claim_the_want():
    """Google Patents is reachable and crawlable, but robots denies every
    search path, so it can do lookup and not search. Counting it as coverage
    reported `uncovered_wants: []` and then failed at run time -- the plan
    claimed coverage it never had.
    """
    plan = build_plan(
        ResearchBrief("Who is patenting AI in London?", geography=("London",),
                      sectors=("AI",), want=("patents",)),
        keys=set())
    assert not plan.tasks
    assert "patents" in plan.uncovered_wants, (
        "an incapable source must not suppress the uncovered want"
    )
    reasons = " ".join(s["reason"] for s in plan.skipped)
    assert "cannot serve" in reasons


def test_the_same_source_is_used_when_the_brief_suits_it():
    plan = build_plan(
        ResearchBrief("What is in US11000000B2?", entities=("US11000000B2",),
                      want=("patents",)),
        keys=set())
    assert [(t.source_key, t.method) for t in plan.tasks] == [
        ("google_patents", "patent")]
    assert "patents" not in plan.uncovered_wants


def test_capability_does_not_affect_sources_that_declare_no_restriction():
    """An empty `methods` means "all", so unrestricted sources are unchanged."""
    plan = build_plan(ResearchBrief("q", want=("policy",)), keys=set())
    assert any(t.source_key == "govuk" for t in plan.tasks)
