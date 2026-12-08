"""Tests for the report synthesis layer.

Offline and deterministic: every timestamp is a fixed input, so nothing here
depends on when it runs. The assertions that matter most are the ones about
ORDER and SURVIVORSHIP -- a report can be factually correct sentence by
sentence and still mislead by burying the gaps, and a dedupe pass that keeps
the wrong duplicate silently downgrades a primary citation to hearsay.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from crawler.connectors.base import ConnectorResult, Finding
from crawler.report import (
    NO_CAVEATS_LINE,
    TITLE_HAMMING_THRESHOLD,
    RunSummary,
    caveats,
    dedupe_findings,
    render,
    render_manifest,
    write,
)
from crawler.sources import Authority

UTC = timezone.utc
T0 = datetime(2026, 12, 7, 9, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 12, 7, 9, 0, 12, tzinfo=UTC)


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def mk_finding(
    *,
    source_key: str = "govuk",
    authority: Authority = Authority.PRIMARY_GOV,
    url: str = "https://www.gov.uk/a",
    title: str = "A reasonably long government announcement about things",
    published: str | None = "2026-11-01",
    summary: str = "Short summary.",
    retrieved_at: datetime = T1,
    fields: dict | None = None,
) -> Finding:
    return Finding(
        source_key=source_key,
        authority=authority,
        url=url,
        title=title,
        published=published,
        summary=summary,
        retrieved_at=retrieved_at,
        fields=dict(fields or {}),
    )


def mk_result(
    source_key: str = "govuk",
    *,
    ok: bool = True,
    findings: list[Finding] | None = None,
    reason: str = "",
    needs_key: str = "",
    signup: str = "",
    requests_made: int = 1,
) -> ConnectorResult:
    return ConnectorResult(
        source_key=source_key,
        ok=ok,
        findings=list(findings or []),
        reason=reason,
        needs_key=needs_key,
        signup=signup,
        requests_made=requests_made,
    )


def mk_summary(**kw) -> RunSummary:
    base = dict(
        question="What is the current state of UK battery manufacturing?",
        brief={"region": "UK", "depth": "deep"},
        results=[],
        started_at=T0,
        finished_at=T1,
    )
    base.update(kw)
    return RunSummary(**base)


# --------------------------------------------------------------------------
# Section order -- the whole reason this module exists
# --------------------------------------------------------------------------


def test_reachability_section_precedes_findings():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])])
    out = render(s)
    i_reach = out.index("## What was and was not reachable")
    i_find = out.index("## Findings")
    assert i_reach < i_find, "the reader must see the evidence gaps first"


def test_all_five_sections_in_contract_order():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])])
    out = render(s)
    positions = [
        out.index("# What is the current state"),
        out.index("## What was and was not reachable"),
        out.index("## Findings"),
        out.index("## Provenance"),
        out.index("## Caveats"),
    ]
    assert positions == sorted(positions)


def test_question_is_the_h1_and_run_stamp_follows():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])])
    lines = render(s).splitlines()
    assert lines[0].startswith("# What is the current state")
    stamp = next(ln for ln in lines[1:5] if ln.startswith("_Run "))
    assert "2026-12-07T09:00:00Z" in stamp
    assert "12.0s" in stamp
    assert "1 sources attempted, 1 returned" in stamp


# --------------------------------------------------------------------------
# Reachability
# --------------------------------------------------------------------------


def test_missing_credential_names_env_var_and_signup_url():
    s = mk_summary(
        results=[
            mk_result(
                "companies_house",
                ok=False,
                reason="no credential",
                needs_key="COMPANIES_HOUSE_KEY",
                signup="https://developer.company-information.service.gov.uk/ (free)",
            )
        ]
    )
    out = render(s)
    assert "COMPANIES_HOUSE_KEY" in out
    assert "https://developer.company-information.service.gov.uk/ (free)" in out
    # and it must say so in the reachability section, not only in the caveats
    reach = out[out.index("## What was and was not reachable"): out.index("## Findings")]
    assert "COMPANIES_HOUSE_KEY" in reach
    assert "developer.company-information.service.gov.uk" in reach


def test_reachability_table_lists_every_attempted_source_with_outcome():
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding(), mk_finding(url="https://www.gov.uk/b",
                                                                 title="Another distinct announcement entirely")]),
            mk_result("wsj", ok=False, reason="robots.txt disallows our agent"),
            mk_result("ons", ok=True, reason="query returned nothing"),
        ]
    )
    reach = render(s)
    reach = reach[reach.index("## What was and was not reachable"): reach.index("## Findings")]
    assert "GOV.UK (policy, statistics, announcements)" in reach
    assert "2 findings" in reach
    assert "Wall Street Journal" in reach
    assert "robots.txt disallows our agent" in reach
    assert "reached, 0 findings" in reach
    assert "3 sources attempted" in reach


def test_reachability_uses_registry_label_and_tier():
    s = mk_summary(results=[mk_result("sec_edgar", findings=[])])
    out = render(s)
    assert "SEC EDGAR (US filings + XBRL)" in out
    assert "Company filings" in out


# --------------------------------------------------------------------------
# Findings grouping and ordering
# --------------------------------------------------------------------------


def test_findings_group_by_tier_in_rank_order():
    s = mk_summary(
        results=[
            mk_result(
                "mixed",
                findings=[
                    mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                               url="https://www.nytimes.com/1",
                               title="Newspaper writes about the battery plant decision"),
                    mk_finding(source_key="govuk", authority=Authority.PRIMARY_GOV,
                               url="https://www.gov.uk/1",
                               title="Government confirms battery plant funding award"),
                    mk_finding(source_key="google_patents", authority=Authority.PRIMARY_IP,
                               url="https://patents.google.com/patent/1",
                               title="Patent filing covering cathode coating process"),
                    mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                               url="https://data.sec.gov/1",
                               title="Annual filing discloses the plant capital commitment"),
                ],
            )
        ]
    )
    out = render(s)
    body = out[out.index("## Findings"): out.index("## Provenance")]
    order = [
        body.index("### Government & regulators"),
        body.index("### Company filings"),
        body.index("### Patents & IP"),
        body.index("### Verified news"),
    ]
    assert order == sorted(order)


def test_aggregator_and_unknown_share_one_other_section():
    s = mk_summary(
        results=[
            mk_result(
                "misc",
                findings=[
                    mk_finding(source_key="agg", authority=Authority.AGGREGATOR,
                               url="https://example.com/1",
                               title="Aggregated listing of recent battery stories"),
                    mk_finding(source_key="who", authority=Authority.UNKNOWN,
                               url="https://example.net/2",
                               title="Unattributed blog post about cell chemistry"),
                ],
            )
        ]
    )
    body = render(s)
    body = body[body.index("## Findings"): body.index("## Provenance")]
    assert body.count("### Other") == 1


def test_within_tier_newest_first_and_undated_last():
    s = mk_summary(
        results=[
            mk_result(
                "govuk",
                findings=[
                    mk_finding(url="https://www.gov.uk/old", published="2024-01-15",
                               title="Older announcement concerning grid connections"),
                    mk_finding(url="https://www.gov.uk/none", published=None,
                               title="Undated guidance note on gigafactory planning"),
                    mk_finding(url="https://www.gov.uk/new", published="2026-11-30",
                               title="Newest announcement concerning plant approval"),
                    mk_finding(url="https://www.gov.uk/mid", published="2025-06-02",
                               title="Middling announcement concerning supply chains"),
                ],
            )
        ]
    )
    body = render(s)
    body = body[body.index("### Government & regulators"): body.index("## Provenance")]
    seq = [body.index(u) for u in ("gov.uk/new", "gov.uk/mid", "gov.uk/old", "gov.uk/none")]
    assert seq == sorted(seq)
    assert "undated" in body


def test_summary_trimmed_at_word_boundary():
    long = ("alpha bravo charlie delta echo foxtrot golf hotel india juliett " * 20).strip()
    s = mk_summary(results=[mk_result(findings=[mk_finding(summary=long)])])
    out = render(s)
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("alpha bravo"))
    shown = line.strip().rstrip("…")
    assert 300 < len(shown) <= 401
    assert not shown.endswith(" ")
    # trimmed between words, so the last token is whole
    assert long.startswith(shown)
    assert line.strip().endswith("…")


def test_unparseable_published_is_shown_as_unparsed_not_as_undated():
    s = mk_summary(results=[mk_result(findings=[mk_finding(published="last Tuesday-ish")])])
    out = render(s)
    assert "date not parsed" in out
    assert "last Tuesday-ish" in out


# --------------------------------------------------------------------------
# Dedupe
# --------------------------------------------------------------------------


def test_identical_urls_collapse():
    a = mk_finding(source_key="govuk", url="https://www.gov.uk/x?utm_source=rss#frag")
    b = mk_finding(source_key="ons", authority=Authority.PRIMARY_GOV,
                   url="https://www.gov.uk/x", title="A completely different headline here")
    out = dedupe_findings([a, b])
    assert len(out) == 1


def test_near_identical_titles_collapse():
    a = mk_finding(url="https://a.example/1",
                   title="Acme Corp raises $50M Series B to expand London operations")
    b = mk_finding(url="https://b.example/2",
                   title="Acme Corp raises $50M in Series B to expand its London operations")
    out = dedupe_findings([a, b])
    assert len(out) == 1


def test_higher_authority_survives_a_title_collision():
    outlet = mk_finding(
        source_key="nyt",
        authority=Authority.VERIFIED_NEWS,
        url="https://www.nytimes.com/story",
        title="Acme Corp raises $50M Series B to expand London operations",
    )
    filing = mk_finding(
        source_key="sec_edgar",
        authority=Authority.PRIMARY_FILING,
        url="https://data.sec.gov/filing",
        title="Acme Corp raises $50M in Series B to expand its London operations",
    )
    # input order puts the outlet first on purpose: arrival order must not win
    out = dedupe_findings([outlet, filing])
    assert len(out) == 1
    assert out[0].source_key == "sec_edgar"
    assert out[0].authority is Authority.PRIMARY_FILING


def test_higher_authority_survives_an_exact_url_collision():
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.gov.uk/announcement")
    gov = mk_finding(source_key="govuk", authority=Authority.PRIMARY_GOV,
                     url="https://www.gov.uk/announcement")
    out = dedupe_findings([outlet, gov])
    assert [f.source_key for f in out] == ["govuk"]


def test_also_reported_by_records_the_dropped_url():
    filing = mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                        url="https://data.sec.gov/filing",
                        title="Acme Corp raises $50M Series B to expand London operations")
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.nytimes.com/story",
                        title="Acme Corp raises $50M in Series B to expand its London operations")
    out = dedupe_findings([filing, outlet])
    assert out[0].fields["also_reported_by"] == ["https://www.nytimes.com/story"]


def test_dedupe_does_not_mutate_its_inputs():
    filing = mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                        url="https://data.sec.gov/filing",
                        title="Acme Corp raises $50M Series B to expand London operations")
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.nytimes.com/story",
                        title="Acme Corp raises $50M in Series B to expand its London operations")
    dedupe_findings([filing, outlet])
    assert filing.fields == {}
    assert outlet.fields == {}


def test_unrelated_titles_do_not_collapse():
    a = mk_finding(source_key="govuk", url="https://www.gov.uk/1",
                   title="Acme Corp raises $50M Series B to expand London operations")
    b = mk_finding(source_key="boe", authority=Authority.PRIMARY_GOV,
                   url="https://www.bankofengland.co.uk/2",
                   title="Bank of England cuts base rate to 4% amid slowing growth")
    assert len(dedupe_findings([a, b])) == 2


def test_same_event_template_different_company_does_not_collapse():
    """The dangerous near-miss: one token differs out of nine.

    SimHash puts this pair inside the threshold, so the proper-noun veto is
    what keeps Revolut's licence from being cited as Monzo's.
    """
    a = mk_finding(source_key="govuk", url="https://www.gov.uk/revolut",
                   title="Revolut granted UK banking licence after three-year wait")
    b = mk_finding(source_key="boe", authority=Authority.PRIMARY_GOV,
                   url="https://www.bankofengland.co.uk/monzo",
                   title="Monzo granted UK banking licence after three-year wait")
    from crawler.dedupe import hamming, simhash

    d = hamming(simhash(a.title, shingle_size=1), simhash(b.title, shingle_size=1))
    assert d <= TITLE_HAMMING_THRESHOLD, "precondition: simhash alone would merge these"
    assert len(dedupe_findings([a, b])) == 2


def test_empty_titles_do_not_all_collapse_into_one():
    """`simhash("") == 0`, so without the token floor every untitled finding
    would sit at distance 0 from every other and the set would become one row."""
    findings = [
        mk_finding(url=f"https://www.gov.uk/{i}", title="") for i in range(3)
    ]
    assert len(dedupe_findings(findings)) == 3


def test_dedupe_is_idempotent_and_preserves_prior_corroboration():
    filing = mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                        url="https://data.sec.gov/filing",
                        title="Acme Corp raises $50M Series B to expand London operations")
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.nytimes.com/story",
                        title="Acme Corp raises $50M in Series B to expand its London operations")
    once = dedupe_findings([filing, outlet])
    twice = dedupe_findings(once)
    assert len(twice) == 1
    assert twice[0].fields["also_reported_by"] == ["https://www.nytimes.com/story"]


def test_dedupe_on_empty_input():
    assert dedupe_findings([]) == []


# --------------------------------------------------------------------------
# Escaping
# --------------------------------------------------------------------------


def test_pipe_in_title_is_escaped_and_provenance_table_keeps_its_shape():
    s = mk_summary(
        results=[
            mk_result(findings=[mk_finding(title="Battery | gigafactory | approved")])
        ]
    )
    out = render(s)
    assert "Battery \\| gigafactory \\| approved" in out
    assert "Battery | gigafactory | approved" not in out

    prov = out[out.index("## Provenance"):]
    rows = [ln for ln in prov.splitlines() if ln.startswith("| ") and "---" not in ln]
    header, data = rows[0], rows[1]
    # 6 columns -> 7 pipes; an unescaped title pipe would push this to 9
    assert header.count("|") == 7
    assert sum(1 for i, ch in enumerate(data)
               if ch == "|" and (i == 0 or data[i - 1] != "\\")) == 7


def test_markdown_injection_in_title_is_neutralised():
    s = mk_summary(
        results=[
            mk_result(findings=[mk_finding(title="[click](https://evil.example) `code` <b>hi</b>")])
        ]
    )
    out = render(s)
    # the brackets are escaped, so no second link can form inside our own
    assert "[click](" not in out
    assert "\\[click\\]" in out
    # no raw HTML and no code span the title did not earn
    assert "<b>" not in out
    assert "\\<b\\>" in out
    assert "`code`" not in out
    assert "\\`code\\`" in out


def test_pipe_in_url_is_percent_encoded():
    s = mk_summary(results=[mk_result(findings=[mk_finding(url="https://www.gov.uk/a|b")])])
    out = render(s)
    assert "https://www.gov.uk/a%7Cb" in out
    prov = out[out.index("## Provenance"):]
    data = [ln for ln in prov.splitlines() if ln.startswith("| ") and "---" not in ln][1]
    assert data.count("|") == 7


def test_empty_title_renders_a_placeholder_link():
    s = mk_summary(results=[mk_result(findings=[mk_finding(title="")])])
    out = render(s)
    assert "(untitled)" in out
    assert "[](" not in out


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_provenance_lists_every_cited_url_with_tier_and_timestamp():
    s = mk_summary(
        results=[
            mk_result(findings=[
                mk_finding(url="https://www.gov.uk/1", title="First distinct announcement about plants",
                           retrieved_at=datetime(2026, 12, 7, 9, 0, 5, tzinfo=UTC)),
                mk_finding(url="https://www.gov.uk/2", title="Second unrelated notice on grid charges",
                           retrieved_at=datetime(2026, 12, 7, 9, 0, 6, tzinfo=UTC)),
            ])
        ]
    )
    prov = render(s)
    prov = prov[prov.index("## Provenance"):]
    assert "https://www.gov.uk/1" in prov
    assert "https://www.gov.uk/2" in prov
    assert "2026-12-07T09:00:05Z" in prov
    assert "2026-12-07T09:00:06Z" in prov
    assert prov.count("Government & regulators") == 2


def test_collapsed_duplicate_urls_remain_traceable_in_provenance():
    filing = mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                        url="https://data.sec.gov/filing",
                        title="Acme Corp raises $50M Series B to expand London operations")
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.nytimes.com/story",
                        title="Acme Corp raises $50M in Series B to expand its London operations")
    s = mk_summary(results=[mk_result(findings=[filing, outlet])])
    out = render(s)
    assert "Collapsed duplicates" in out
    assert "https://www.nytimes.com/story" in out


# --------------------------------------------------------------------------
# Caveats
# --------------------------------------------------------------------------


def test_caveat_for_a_failed_source():
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding()]),
            mk_result("sec_edgar", ok=False, reason="HTTP 503 from data.sec.gov"),
        ]
    )
    cav = render(s)
    cav = cav[cav.index("## Caveats"):]
    assert "Source returned nothing" in cav
    assert "SEC EDGAR" in cav
    assert "HTTP 503" in cav


def test_caveat_quotes_a_fail_verdict():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])], tier2_verdict="FAIL")
    cav = render(s)
    cav = cav[cav.index("## Caveats"):]
    assert '"FAIL"' in cav
    assert "Tier 2" in cav


@pytest.mark.parametrize("verdict", ["WARN", "FAIL", "SKIPPED", "ERROR"])
def test_caveat_fires_for_every_non_pass_verdict(verdict):
    s = mk_summary(results=[mk_result(findings=[mk_finding()])], tier2_verdict=verdict)
    assert any(f'"{verdict}"' in c for c in caveats(s))


def test_pass_verdict_emits_no_verdict_caveat():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])], tier2_verdict="PASS")
    assert not any("Tier 2" in c for c in caveats(s))


def test_caveat_for_a_structural_failure():
    s = mk_summary(
        results=[mk_result(findings=[mk_finding()])],
        validation={
            "total_records": 40,
            "total_flagged": 0,
            "flag_rate": 0.0,
            "structural_failures": [
                {
                    "host": "www.gov.uk",
                    "field": "author",
                    "pages": 40,
                    "detail": "'author' was never populated across 40 pages on www.gov.uk",
                }
            ],
        },
    )
    cav = render(s)
    cav = cav[cav.index("## Caveats"):]
    assert "Field never populated" in cav
    assert "'author' was never populated across 40 pages on www.gov.uk" in cav


def test_caveat_for_high_flag_rate():
    s = mk_summary(
        results=[mk_result(findings=[mk_finding()])],
        validation={"total_records": 100, "total_flagged": 44, "flag_rate": 0.44,
                    "structural_failures": []},
    )
    cav = [c for c in caveats(s) if "flag rate" in c]
    assert cav and "44%" in cav[0] and "44 of 100" in cav[0]


def test_no_caveat_for_acceptable_flag_rate():
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding()]),
            mk_result("sec_edgar", findings=[
                mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                           url="https://data.sec.gov/1",
                           title="Filing discloses the capital commitment in detail")
            ]),
        ],
        validation={"total_records": 100, "total_flagged": 5, "flag_rate": 0.05,
                    "structural_failures": []},
    )
    assert not any("flag rate" in c for c in caveats(s))


def test_caveat_for_single_source():
    s = mk_summary(results=[mk_result("govuk", findings=[mk_finding()])])
    cav = [c for c in caveats(s) if "Single-source" in c]
    assert cav and "GOV.UK" in cav[0]


def test_caveat_for_zero_primary_sources():
    s = mk_summary(
        results=[
            mk_result("nyt", findings=[
                mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                           url="https://www.nytimes.com/1",
                           title="Newspaper reports on the gigafactory decision")
            ]),
            mk_result("crunchbase", findings=[
                mk_finding(source_key="crunchbase", authority=Authority.MARKET_DATA,
                           url="https://www.crunchbase.com/1",
                           title="Database entry listing the funding round details")
            ]),
        ]
    )
    cav = caveats(s)
    assert any("No primary sources" in c for c in cav)
    assert not any("Single-source" in c for c in cav)


def test_caveat_for_stale_findings_when_question_implies_currency():
    s = mk_summary(
        question="What is the current state of UK battery manufacturing?",
        results=[
            mk_result("govuk", findings=[mk_finding(published="2019-03-01")]),
            mk_result("sec_edgar", findings=[
                mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                           url="https://data.sec.gov/1", published="2026-10-01",
                           title="Filing discloses the capital commitment in detail")
            ]),
        ],
    )
    cav = [c for c in caveats(s) if "Stale evidence" in c]
    assert cav and "1 of 2" in cav[0] and "2019-03-01" in cav[0]


def test_no_stale_caveat_for_a_historical_question():
    s = mk_summary(
        question="What did Acme file with the SEC in 2019?",
        results=[
            mk_result("govuk", findings=[mk_finding(published="2019-03-01")]),
            mk_result("sec_edgar", findings=[
                mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                           url="https://data.sec.gov/1", published="2019-04-01",
                           title="Filing discloses the capital commitment in detail")
            ]),
        ],
    )
    assert not any("Stale evidence" in c for c in caveats(s))


def test_no_caveats_emits_the_explicit_none_line():
    s = mk_summary(
        question="What did Acme file with the SEC in 2019?",
        results=[
            mk_result("govuk", findings=[mk_finding(published="2019-03-01")]),
            mk_result("sec_edgar", findings=[
                mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                           url="https://data.sec.gov/1", published="2019-04-01",
                           title="Filing discloses the capital commitment in detail")
            ]),
        ],
        tier2_verdict="PASS",
        validation={"total_records": 10, "total_flagged": 0, "flag_rate": 0.0,
                    "structural_failures": []},
    )
    assert caveats(s) == []
    out = render(s)
    section = out[out.index("## Caveats"):]
    assert NO_CAVEATS_LINE in section
    assert section.strip() != "## Caveats"


def test_caveat_order_puts_coverage_before_corroboration():
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding()]),
            mk_result("wsj", ok=False, reason="robots.txt disallows our agent"),
        ],
        tier2_verdict="WARN",
    )
    cav = caveats(s)
    assert "Source returned nothing" in cav[0]
    assert "Tier 2" in cav[1]
    assert any("Single-source" in c for c in cav[2:])


# --------------------------------------------------------------------------
# Degenerate input -- none of this may raise
# --------------------------------------------------------------------------


def test_render_with_zero_findings():
    out = render(mk_summary(results=[mk_result("govuk", ok=True, reason="nothing matched")]))
    assert "No findings were retrieved" in out
    assert "## Provenance" in out


def test_render_with_all_sources_failed():
    s = mk_summary(
        results=[
            mk_result("wsj", ok=False, reason="robots.txt disallows our agent"),
            mk_result("linkedin", ok=False, reason="ToS prohibits scraping"),
        ]
    )
    out = render(s)
    assert "2 could not be reached" in out
    assert "No findings were retrieved" in out
    assert "nothing to trace" in out


def test_render_with_no_results_at_all():
    out = render(mk_summary(results=[]))
    assert "No sources were attempted" in out


def test_render_with_validation_none():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])], validation=None)
    assert "## Caveats" in render(s)


def test_render_with_crawl_stats_none_and_no_finish_time():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])],
                   crawl_stats=None, finished_at=None)
    out = render(s)
    assert "no finish time recorded" in out


def test_render_with_crawl_stats_present():
    s = mk_summary(results=[mk_result(findings=[mk_finding()])],
                   crawl_stats={"fetched": 12, "elapsed_s": 3.0})
    assert render(s)


def test_render_with_unparseable_published_string():
    s = mk_summary(results=[mk_result(findings=[mk_finding(published="¯\\_(ツ)_/¯")])])
    assert "date not parsed" in render(s)


def test_render_with_empty_title_finding():
    s = mk_summary(results=[mk_result(findings=[mk_finding(title="")])])
    out = render(s)
    assert "(untitled)" in out


def test_render_with_empty_question():
    s = mk_summary(question="", results=[mk_result(findings=[mk_finding()])])
    assert render(s).startswith("# (no question recorded)")


def test_render_with_a_bare_string_authority():
    """`Finding.authority` is typed as `Authority`, but it is a `str` enum and
    a connector could hand over the raw value. Coerce, do not explode."""
    f = mk_finding()
    object.__setattr__(f, "authority", "primary_gov")
    s = mk_summary(results=[mk_result(findings=[f])])
    assert "Government & regulators" in render(s)


def test_render_with_an_unknown_authority_string():
    f = mk_finding()
    object.__setattr__(f, "authority", "not_a_tier")
    s = mk_summary(results=[mk_result(findings=[f])])
    assert "### Other" in render(s)


def test_render_with_unregistered_source_key():
    s = mk_summary(
        results=[mk_result("some_blog", findings=[
            mk_finding(source_key="some_blog", authority=Authority.UNKNOWN,
                       url="https://blog.example/1",
                       title="A blog post about battery cell manufacturing")
        ])]
    )
    out = render(s)
    assert "some_blog" in out
    assert "Other" in out


def test_findings_from_a_not_ok_result_still_appear():
    """A partial failure can still have returned rows; dropping them silently
    would be the same class of error as hiding an unreachable source."""
    s = mk_summary(
        results=[mk_result("govuk", ok=False, reason="timed out after 2 of 5 pages",
                           findings=[mk_finding()])]
    )
    out = render(s)
    assert "A reasonably long government announcement" in out
    assert "timed out after 2 of 5 pages" in out


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_render_is_byte_identical_across_calls():
    s = mk_summary(
        results=[
            mk_result("nyt", findings=[
                mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                           url="https://www.nytimes.com/1", published="2026-05-05",
                           title="Newspaper reports on the gigafactory decision")
            ]),
            mk_result("govuk", findings=[
                mk_finding(url="https://www.gov.uk/1", published="2026-05-05"),
                mk_finding(url="https://www.gov.uk/2", published="2026-05-05",
                           title="A second same-day notice about grid charges"),
            ]),
            mk_result("companies_house", ok=False, reason="no credential",
                      needs_key="COMPANIES_HOUSE_KEY", signup="https://example.invalid/signup"),
        ],
        validation={"total_records": 10, "total_flagged": 4, "flag_rate": 0.4,
                    "structural_failures": []},
        tier2_verdict="WARN",
    )
    assert render(s) == render(s)


def test_render_is_insensitive_to_result_input_order():
    """Same evidence, different arrival order -> the same report.

    Connectors finish in whatever order the network allows, so letting that
    order leak into the document would make two identical runs diff."""
    a = mk_result("govuk", findings=[mk_finding(url="https://www.gov.uk/1")])
    b = mk_result("sec_edgar", findings=[
        mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                   url="https://data.sec.gov/1",
                   title="Filing discloses the capital commitment in detail")
    ])
    c = mk_result("wsj", ok=False, reason="robots.txt disallows our agent")
    assert render(mk_summary(results=[a, b, c])) == render(mk_summary(results=[c, b, a]))


def test_brief_key_order_does_not_leak_into_the_manifest():
    s1 = mk_summary(brief={"a": 1, "z": 2, "m": 3}, results=[mk_result(findings=[mk_finding()])])
    s2 = mk_summary(brief={"z": 2, "m": 3, "a": 1}, results=[mk_result(findings=[mk_finding()])])
    assert json.dumps(render_manifest(s1), sort_keys=True) == json.dumps(
        render_manifest(s2), sort_keys=True
    )


# --------------------------------------------------------------------------
# Manifest and write
# --------------------------------------------------------------------------


def test_manifest_carries_question_brief_sources_and_findings():
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding()]),
            mk_result("companies_house", ok=False, reason="no credential",
                      needs_key="COMPANIES_HOUSE_KEY", signup="https://example.invalid/s"),
        ],
        tier2_verdict="WARN",
        validation={"total_records": 3, "total_flagged": 0, "flag_rate": 0.0,
                    "structural_failures": []},
    )
    m = render_manifest(s)
    assert m["question"] == s.question
    assert m["brief"] == {"region": "UK", "depth": "deep"}
    assert m["tier2_verdict"] == "WARN"
    assert m["validation"]["total_records"] == 3

    keys = {d["source_key"]: d for d in m["sources"]}
    assert keys["companies_house"]["ok"] is False
    assert keys["companies_house"]["needs_key"] == "COMPANIES_HOUSE_KEY"
    assert keys["companies_house"]["signup"] == "https://example.invalid/s"
    assert keys["govuk"]["count"] == 1

    f = m["findings"][0]
    assert set(f) >= {"url", "authority", "title", "published", "source_key"}
    assert f["url"] == "https://www.gov.uk/a"
    assert f["authority"] == "primary_gov"
    assert f["is_primary"] is True


def test_manifest_is_json_serializable_with_awkward_brief_values():
    s = mk_summary(
        brief={"when": T0, "tags": {"b", "a"}, "obj": object(), 3: "int key"},
        results=[mk_result(findings=[mk_finding()])],
    )
    text = json.dumps(render_manifest(s))
    back = json.loads(text)
    assert back["brief"]["when"] == "2026-12-07T09:00:00Z"
    assert back["brief"]["tags"] == ["a", "b"]


def test_manifest_counts_match_the_dedupe():
    filing = mk_finding(source_key="sec_edgar", authority=Authority.PRIMARY_FILING,
                        url="https://data.sec.gov/filing",
                        title="Acme Corp raises $50M Series B to expand London operations")
    outlet = mk_finding(source_key="nyt", authority=Authority.VERIFIED_NEWS,
                        url="https://www.nytimes.com/story",
                        title="Acme Corp raises $50M in Series B to expand its London operations")
    m = render_manifest(mk_summary(results=[mk_result(findings=[filing, outlet])]))
    assert m["counts"]["findings_raw"] == 2
    assert m["counts"]["findings_deduped"] == 1
    assert m["counts"]["findings_primary"] == 1
    assert m["findings"][0]["also_reported_by"] == ["https://www.nytimes.com/story"]


def test_write_creates_both_files_and_the_manifest_round_trips(tmp_path):
    s = mk_summary(
        results=[
            mk_result("govuk", findings=[mk_finding()]),
            mk_result("wsj", ok=False, reason="robots.txt disallows our agent"),
        ],
        tier2_verdict="PASS",
    )
    run_dir = tmp_path / "runs" / "20261207T090000Z"
    paths = write(s, run_dir)

    assert paths["report"].exists() and paths["report"].name == "report.md"
    assert paths["manifest"].exists() and paths["manifest"].name == "manifest.json"

    md = paths["report"].read_text(encoding="utf-8")
    assert md == render(s)
    assert md.index("## What was and was not reachable") < md.index("## Findings")

    data = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert data["question"] == s.question
    assert data["counts"]["sources_attempted"] == 2
    assert [d["source_key"] for d in data["sources"]] == ["govuk", "wsj"]


def test_write_is_byte_stable_on_a_second_call(tmp_path):
    s = mk_summary(results=[mk_result(findings=[mk_finding()])])
    p1 = write(s, tmp_path / "r")
    first = (p1["report"].read_bytes(), p1["manifest"].read_bytes())
    p2 = write(s, tmp_path / "r")
    assert (p2["report"].read_bytes(), p2["manifest"].read_bytes()) == first


def test_write_accepts_a_missing_parent_directory(tmp_path):
    s = mk_summary(results=[])
    paths = write(s, tmp_path / "deep" / "nested" / "run")
    assert paths["report"].exists()


def test_write_on_a_completely_empty_run(tmp_path):
    s = RunSummary(question="anything?", started_at=T0)
    paths = write(s, tmp_path / "empty")
    assert json.loads(paths["manifest"].read_text(encoding="utf-8"))["counts"][
        "findings_raw"
    ] == 0
    assert "## Caveats" in paths["report"].read_text(encoding="utf-8")
