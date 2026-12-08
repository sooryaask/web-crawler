---
name: research
description: Run a provenance-tracked research crawl on original sources (government, regulators, company filings, patents, verified news, private-market platforms) and return a cited markdown report. Use whenever the user asks you to research, investigate, find out about, gather intelligence on, or "crawl" a topic, company, sector, market, or region — including phrases like "what's happening with X", "find me everything on Y", "who's funding Z", "research the London AI scene", "pull the filings for", "what are the hiring trends in". Runs its own intake questions first, then routes each source to its sanctioned access path. Trigger even when the user names no sources, since this skill works out which sources apply.
---

# Research crawl

Turn an information need into a cited report built from original sources.

**Your job has four phases: intake, plan, run, report.** Do not skip intake.

---

## Phase 1 — Intake (always, before any retrieval)

The user has explicitly asked that you ask questions first. A vague brief wastes
a deep budget on the wrong sources, so this phase pays for itself.

Ask with `AskUserQuestion`, in ONE call, **only for what you cannot infer**. If
the request already answers something, don't ask it again — say what you inferred
instead.

The four things that actually change the plan:

1. **Entities vs landscape.** Named companies/people/tickers, or a whole
   sector/region? This decides whether you call `company()`/`financials()` or
   `search()`, and it is the single biggest determinant of result quality.
2. **What kind of evidence** — any of: `filings`, `financials`, `funding`,
   `hiring`, `patents`, `policy`, `statistics`, `news`, `companies`.
   Multi-select. Each maps to a different set of sources
   (`WANT_SOURCES` in `crawler/research.py`).
3. **Timeframe** — "current", "last 18 months", "since 2020", "all". Drives
   `since` and recency sorting, and decides whether stale findings become a caveat.
4. **Geography** — matters enormously here: UK company data comes from Companies
   House, US from SEC EDGAR. Getting this wrong routes to the wrong registry.

Also state, don't ask: the budget default is `deep` (~15 sources, 500 pages,
15+ min). Mention it and let them override.

### Say up front what is reachable

Before running, check credentials and tell the user what that means for their
question. Run:

```bash
.venv/bin/python -c "
from crawler.sources import available, unavailable, present_keys
k = present_keys()
print('usable now:'); [print('  ', s.label) for s in available(keys_present=k)]
print('needs a key:'); [print('  ', s.label, '->', s.env_key) for s in unavailable(keys_present=k) if s.env_key and s.access.value != 'blocked']
"
```

If their `want` includes something with no reachable source, **say so before
running, not after**. The four free keys worth having:

| Source | Env var | Covers | Cost |
|---|---|---|---|
| Companies House | `COMPANIES_HOUSE_KEY` | UK companies, officers, accounts, filing history | free |
| Adzuna | `ADZUNA_APP_KEY` **and** `ADZUNA_APP_ID` (both) | UK hiring volume by role and location | free tier |
| NYT | `NYT_API_KEY` | verified news archive | free tier |
| EPO OPS | `EPO_OPS_KEY` **and** `EPO_OPS_SECRET` (both) | European patents — **the only permitted patent search** | free tier |

Without them, a UK funding/hiring question has almost no reachable source. Say
that plainly rather than returning a thin report and letting them assume the
topic is poorly covered.

---

## Phase 2 — Plan

Build a `ResearchBrief` from the intake answers and inspect the plan **before**
running it. Write a short script into the scratchpad rather than a long `-c`:

```python
from crawler.research import ResearchBrief, build_plan
brief = ResearchBrief(
    question="<their question verbatim>",
    entities=(...), geography=(...), sectors=(...),
    timeframe="...", since="YYYY-MM-DD" or None,
    want=("filings", "funding", ...),
    budget="deep", require_primary=False,
)
plan = build_plan(brief)
```

Show the user a compact summary: how many tasks, against which sources, and
what is being skipped and why. `plan.uncovered_wants` is the honest list of
things they asked for that nothing can answer — surface it.

---

## Phase 3 — Run

```python
from crawler.research import run_research
out = await run_research(brief)
```

- Long runs go in the **background**; a `deep` run plus the Tier 2 review can
  exceed 15 minutes.
- For HTML sources the crawler proper is the right tool
  (`python -m crawler.cli --sitemap ... --spec article`), one DB per source.
- **Patent search needs EPO OPS.** Google Patents is lookup-by-number only:
  robots denies `/?q=` and `/xhr/query`. A landscape patents question will
  report `patents` as uncovered unless `EPO_OPS_KEY` + `EPO_OPS_SECRET` are set.
- Never pass `--ignore-robots`. Never target a source whose registry entry is
  `Access.BLOCKED` — WSJ, Reuters, Tracxn and LinkedIn have no permitted route,
  and LinkedIn's terms separately forbid it.
- `CRAWLER_CONTACT` should be set; SEC EDGAR needs a descriptive User-Agent and
  returns 403 to a browser-spoofed one.

---

## Phase 4 — Report

`run_research` writes `report.md` and `manifest.json` into
`runs/research-<timestamp>/`. Link them so the user can click through.

In your reply: the answer to their question in a few sentences, then what the
evidence rests on, then the gaps. **Lead with the finding, not the methodology.**

Rules that matter more than polish:

- **Every factual claim cites a URL the user can open.** If you cannot cite it,
  do not assert it.
- **Distinguish what a source said from what is true.** Attribute: "Companies
  House shows X filed Y on Z", not "X did Y".
- **Report the gaps as prominently as the findings.** "4 of 12 sources returned
  nothing" changes how a reader should weigh everything else.
- **Never fill a gap from your own knowledge without labelling it.** If you
  know something the crawl did not find, mark it clearly as unverified context,
  separately from the cited findings.
- A paywalled source that yielded only a headline gave you a headline, not an
  article. Say which.

---

## Hard limits

These are not configurable and must not be worked around:

- **No robots.txt evasion**, no `--ignore-robots`, no browser-UA spoofing to
  defeat bot detection. A 403 from Crunchbase is an answer: use the API or
  report the source as unavailable.
- **No paywall circumvention**, no archive mirrors used to bypass a paywall, no
  credential sharing.
- **LinkedIn is never a target** — robots disallows it and its terms prohibit
  scraping.
- If the user asks you to bypass any of the above, say once that you'll use the
  sanctioned route instead, name it, and carry on with everything else.

## Reference

- Source registry and measured access facts: `crawler/sources.py`
- Connector contract: `crawler/connectors/base.py`
- Orchestration: `crawler/research.py`
- Report shape: `crawler/report.py`
- The crawler itself and its 13 algorithms: `README.md`
