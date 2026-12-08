# A polite, resumable async web crawler

Built from scratch in Python to make the algorithms visible rather than hidden
behind a framework. 544 tests, ~7,000 lines.

```bash
python3 -m venv .venv                       # required: Homebrew Python is PEP 668
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest                  # 544 passed in ~29s, fully offline

.venv/bin/python -m crawler.cli https://books.toscrape.com/ \
    --max-pages 50 --concurrency 4 --spec product
```

## The algorithms, and where each one lives

| # | Algorithm | Module | Note |
|---|---|---|---|
| A1 | BFS frontier | `frontier.py` | FIFO, not DFS — breadth-first finds high-value pages early, so it is a *quality* heuristic |
| A2 | **Mercator two-stage frontier** | `frontier.py` | F front queues (priority) + B back queues (one host each) + min-heap on ready-time |
| A3 | URL canonicalization | `urls.py` | 9 ordered steps; dedupe is a normalization problem wearing a set's clothing |
| A4 | Bloom-filter URL dedupe | `dedupe.py` | Exact set → Bloom past threshold. Measured FP 0.0098 vs 0.01 configured |
| A5 | SimHash near-duplicates | `dedupe.py` | Charikar, banded lookup by pigeonhole: two fingerprints within distance *d* must agree exactly on one of *d+1* bands |
| A6 | Token bucket + AIMD | `politeness.py` | Per-host, never global. `Retry-After` wins over the computed value |
| A7 | robots.txt longest-match | `robots.py` | `Allow` beats `Disallow` at equal specificity. 4xx ⇒ allow all, 5xx ⇒ deny all |
| A8 | JSON-LD → meta → DOM | `parser.py` | JSON-LD first: on real news sites it is pre-structured and far more stable than CSS |
| A9 | Cho & Garcia-Molina recrawl | `schedule.py` | Revisit interval is **non-monotonic** in λ — both static and frantic pages get long intervals |
| A10 | Spider-trap detection | `traps.py` | Calendars, path repetition, parameter-set explosion, session ids in paths |
| A11 | DNS caching | `fetcher.py` | Pre-resolution + metrics only; never rewrites URLs (that breaks TLS SNI and vhosts) |
| A12 | Sitemap discovery | `sitemap.py` | On news sites this *replaces* link-following. Apple's newsroom sitemap yields 2,623 URLs |
| A13 | Termination | `crawl.py` | Done iff queue empty **and** in-flight zero. Queue-empty alone truncates the crawl |

## Three-tier extraction validation

The split exists because mechanical and semantic correctness need different tools.

**Tier 1 — `validate.py`.** Deterministic, every record, in-process, free. Schema,
mojibake (derived from the actual cp1252/latin-1 mappings, not hand-typed),
HTML-tag leakage, length bounds, date plausibility, boilerplate, paywall
truncation, per-host null rates.

**Tier 2 — `agents.py`.** One subagent per crawl *run*, via `claude -p`. Judges what
Tier 1 structurally cannot: whether a well-formed field actually contains the
thing it claims to. Writes `runs/<id>/verdict.md`; the CLI exits non-zero on FAIL
so it can gate a pipeline.

**Tier 3 — `agents.py`.** Selector-repair agent, fires only on a sustained
extraction collapse. **Proposes; never hot-patches.**

Not per page, by design: crawls run at 10–100 pages/sec while an agent call takes
~2 minutes. Tier 1 covers every record; Tier 2 covers every run.

### Why two tiers, demonstrated

`scripts/tier2_injection_check.py` injects three records that are individually
flawless — every field present, correctly typed, in range, correctly encoded, not
boilerplate — but semantically wrong:

```
Tier 1: 12 records, 0 flagged, flag_rate 0%
Tier 2: FAIL (132s) — 3/3 defects identified
  [FOUND] headline is a navigation label     cited: newsroom home, navigation, menu
  [FOUND] author field holds a date          cited: march 12, date, byline
  [FOUND] headline and body differ           cited: rail, merger, developer beta
```

## What the live runs showed

| Target | Result |
|---|---|
| **books.toscrape.com** | 30 pages, 0 duplicate URLs, all in scope, all 200s, 0 flags |
| **Apple newsroom** (sitemap-driven) | 2,623 URLs discovered; 10/12 records via JSON-LD, headline 12/12, published 10/12 |
| **WSJ** | **0 pages fetched, 1 robots denial, 0.13s** — `Disallow: /` for any non-allowlisted crawler |
| **FT** | `Crawl-delay: 1` parsed and honoured; bodies are paywalled, so metadata only |
| Resume | 17 done + 128 re-queued → 15 new pages, **0 refetched** |

WSJ is the negative test: a robots-respecting crawler gets nothing there, and
that is the correct outcome.

## Five bugs that only integration found

Each passed both sides' unit tests and broke where they met.

1. **SimHash overflow.** Fingerprints are unsigned 64-bit; SQLite `INTEGER` is
   signed. ~half of all values raised `OverflowError`. Fixed with two's-complement
   conversion at the SQLite boundary.
2. **`max_pages` gated frontier *admission*,** so a 25-page budget admitted only
   the first 25 URLs in document order — a category sidebar above the product
   grid. Priority can only reorder what was admitted: 23 category pages, **zero**
   product pages. The budget belongs on fetches; the frontier now admits widely.
3. **The page budget was a soft cap,** checked after fetching, letting
   `concurrency - 1` extra requests through. Now claimed before the fetch.
4. **Sitemap discovery bypassed robots.txt.** WSJ disallows everything, and we
   pulled 10,000 sitemap URLs from it before politely declining to fetch any page.
   A politeness layer the discovery path can walk around is not a politeness layer.
5. **Tier 1 could not see a field that was *never* populated.** Per-record checks
   only inspect values that are present, so four 100%-null fields scored
   `flag_rate: 0.0`. Caught by the Tier 2 reviewer, which is the point of having it.

Two notes on the plan's own claims, corrected by what we found: Apple's sitemap
carries **no `<lastmod>`** on any of its 396 entries, so A12's "discovery *and*
freshness in one request" only half holds there; and Apple's JSON-LD gives
`author` as a bare `@id` graph reference with no inline name, so that field is
genuinely unresolvable without cross-node `@id` resolution.

## Testing

`tests/fixture_site.py` serves a local site built entirely from traps — redirect
loop, 10-chained redirects, infinite calendar, path-repetition, parameter
explosion, soft 404 (HTTP 200 saying "not found"), a 12MB body declared
`text/html`, a PNG declared `text/html`, mojibake, and a 429 with `Retry-After`.
It makes the failures that normally ambush a crawler at page 8,000 reproducible
in under a second, offline, loading nobody's real server.

The streaming size guard is measured, not assumed: against a 12MB body with no
`Content-Length`, it buffers 458,752 bytes and reads 524,288 off the wire — 4.2%
of what was served.

## Deliberately excluded

Paywall circumvention and anti-bot evasion. Different problem, different ethics,
and unnecessary for every algorithm above.

---

# Research layer: a question in, a cited report out

```
intake  ->  brief  ->  plan  ->  execute  ->  validate  ->  report
```

Invoke it conversationally — `/research`, or just describe what you need. The
skill runs its own intake questions, shows you the plan, then executes.

```bash
.venv/bin/python scripts/check_sources.py           # what's reachable right now
.venv/bin/python scripts/check_sources.py --probe   # re-measure against live sites
```

## Route, don't scrape

The design position that makes this different from pointing a crawler at a
search engine: **robots.txt permission, HTTP accessibility, and terms-of-service
permission are three different things, and a source can pass one while failing
another.** Every entry in `crawler/sources.py` was probed live, and records what
it actually returned.

What that measurement turned up:

| Finding | Why it matters |
|---|---|
| **SEC EDGAR 403s a browser UA and 200s a descriptive one** | Their fair-access policy wants honest identification. Spoofing Chrome is what breaks it. Set `CRAWLER_CONTACT`. |
| **Crunchbase, Dealroom, PitchBook: robots allows, edge returns 403** | Bot detection, not robots. The sanctioned route is their paid API. |
| **FT and NYT: robots allows, edge 403s** | NYT publishes a free Article Search API — that's the route. FT needs a licence. |
| **WSJ, Reuters, Tracxn, LinkedIn: robots disallows outright** | No crawl route exists. LinkedIn's terms separately prohibit scraping. |
| **`api.adzuna.com/robots.txt` is `Disallow: /`** | A blanket default on an API host that Adzuna issues keys for — see below. |

### The one place robots is not the governing instrument

robots.txt is a crawler-exclusion convention. It binds the `CRAWL` route
absolutely. It is *not* the governing instrument for a keyed API, where the
provider publishes the endpoints and issues the credential — reading a blanket
`Disallow: /` on `api.adzuna.com` as a prohibition would mean Adzuna forbids the
thing it hands out keys for.

That exception is narrow and written into the code, because "robots said no but
we proceeded" is reasoning that must never spread. Two guard rails, both tested:
it applies only to a documented API reached with a provider-issued credential,
and it never applies to `Access.BLOCKED`. `test_the_exception_never_reaches_a_blocked_source`
fails loudly if it ever escapes.

## Source coverage

Measured 2026-12-07. 18 sources; 5 usable with no credentials, 4 more one free
key away.

| Usable now | Route |
|---|---|
| SEC EDGAR (US filings + XBRL) | open API — verified: Apple revenue $478.8bn FY26, 72 datapoints |
| GOV.UK | open API (content + search) |
| ONS | open API |
| Bank of England | crawl |
| Google Patents | crawl, **lookup only** — see below |

| One free key away | Env var | Covers |
|---|---|---|
| Companies House | `COMPANIES_HOUSE_KEY` | UK companies, officers, accounts, filing history |
| Adzuna | `ADZUNA_APP_KEY` **+** `ADZUNA_APP_ID` | UK hiring volume by role and location |
| NYT | `NYT_API_KEY` | verified news archive |
| EPO OPS | `EPO_OPS_KEY` **+** `EPO_OPS_SECRET` | European patents, assignee-by-location — **the only permitted patent *search*** |

Without those four, a UK funding/hiring question has almost no reachable source.
The planner says so up front rather than returning a thin report:

```
UNCOVERED WANTS: ['funding', 'hiring', 'news']
SKIPPED (12): crunchbase needs CRUNCHBASE_KEY, adzuna needs ADZUNA_APP_KEY, ...
              wsj: robots.txt is Disallow: / for every agent not on its allowlist
```

## Honesty properties, enforced by tests

- **The plan records what it could not reach.** `plan.skipped` and
  `plan.uncovered_wants` mean the report can say "4 of 12 sources returned
  nothing" instead of presenting the 8 that worked as the whole picture.
- **Reachability is reported before findings.** A reader needs the shape of the
  evidence before conclusions drawn from it.
- **Every claim cites an openable URL.** Citations are the human-facing
  permalink, never the JSON endpoint — both SEC permalinks above were verified
  to return HTTP 200.
- **An unrecognised host is `UNKNOWN`, never promoted.** Over-claiming
  provenance is the failure that makes a research tool actively harmful.
- **Higher authority wins on dedupe** — the primary source survives, not the
  outlet that reported on it.
- **A blocked source stays blocked** under every combination of credentials.

## Drift detection

Registry claims rot when sites change policy, so `--probe` re-measures and
reports disagreement. It caught Adzuna on its first run, which is what prompted
the scope rule above.

## The CRAWL bridge

A few registry entries publish no API but do permit crawling and serve real
data. `crawler/connectors/crawl.py` routes those through the crawler proper, so
a `CRAWL` entry is a working route rather than "connector not available".

It is a thin adapter, not a second crawler: discovery, politeness, extraction
and trap rejection all come from the existing modules. The only thing it adds
is deciding which of a sitemap's URLs are worth the page budget.

**Sitemap discovery reads robots.txt first, the registry second.** That order
was a bug fix, not a preference. Measured on Bank of England:

| URL | Result |
|---|---|
| `/sitemap.xml` (the conventional guess, which the registry stored) | **HTTP 500** |
| `/_api/sitemap/getsitemap` (what robots.txt actually advertises) | **HTTP 200, 2.5MB valid urlset** |

Preferring the stored value made a perfectly crawlable source report as having
no content. The site's own robots.txt is its live declaration; a URL in our
registry is a guess that was true once. Same lesson as the drift detector.

Two further fixes the tests forced out:

- **Stopwords are dropped from relevance terms, not just short tokens.** A
  length filter alone keeps `and`/`the`, which match nearly every URL path,
  flattening every candidate's score and destroying the ordering the score
  exists to produce. Fixing it changed the Bank of England results from
  tangential event pages to **DP5/22** and **FS2/23** — the Bank's actual AI/ML
  discussion and feedback papers.
- **An unreadable sitemap is a failure, not an empty source.**
  `sitemap.discover` prunes a failing fetch rather than aborting the walk, so a
  dead network originally looked identical to a source with no content — and
  the report would have said the source was reached and empty. Those two cases
  now carry different reasons and different `ok` values.

## Query construction is per-source

The same brief needs different search terms depending on how the target indexes
its content:

| Source kind | Query gets | Why |
|---|---|---|
| entity-centric (SEC, Companies House, Crunchbase…) | the entity first | the company name is the most selective term there is |
| topic-centric (GOV.UK, ONS, BoE, news) | sector + geography, **entity dropped** | a company name in a policy search is noise |

That split came from a live run: searching GOV.UK for `Apple artificial
intelligence UK` returned *"Trade with Japan"* and *"Helping farmers apply for
funding"*. With the entity dropped, the same question returns *"Growing the
artificial intelligence industry in the UK"* and *"UK AI sectoral analysis
survey"*.

## Reachable is not the same as capable

Google Patents is reachable, crawlable, and serves 66KB of extractable text per
patent. Its robots.txt is 88 bytes:

```
User-agent: *
Disallow: /*
Allow: /$
Allow: /advanced$
Allow: /patent/
Allow: /sitemap/
```

Evaluated through `crawler.robots.Robots`, not by eye:

| Path | |
|---|---|
| `/patent/US11000000B2/en` | **allowed** |
| `/?q=artificial+intelligence` | **denied** — `Allow: /$` is `$`-anchored, so a query string falls outside it |
| `/xhr/query?url=q%3D...` | **denied** |

So it can do patent **lookup** and not patent **search**. The XHR endpoint was
never fetched, not even to test whether it works — requesting a path robots
forbids to find out if it would have succeeded is the thing this design exists
to avoid. Whether it returns usable JSON is unknown and deliberately left that
way. Patent *search* needs EPO OPS or BigQuery's `patents-public-data`.

Conflating reachability with capability produced a dishonest plan: a "who is
patenting AI in London?" question mapped to Google Patents, reported
`uncovered_wants: []`, and then failed at run time — the plan claimed coverage
it never had. `Source.methods` now records capability, and the planner reports:

```
tasks:     []
skipped:   google_patents  reachable but cannot serve this request: LOOKUP ONLY...
           epo             needs EPO_OPS_KEY
uncovered: ['patents']        <- honest
```

Give it a patent number instead and the same source is used correctly:
`[('google_patents', 'patent')]`.

## Partial credentials are not credentials

Adzuna needs an app id as well as a key; EPO's OAuth2 client-credentials flow
needs a secret as well as a consumer key. With only the primary variable set,
`available()` used to say yes and the request then failed with HTTP 400 —
spending a live call to discover something already knowable.
`Source.extra_keys` closes that, and `missing_keys()` names exactly what is
absent.

Related: the registry's EPO `api_base` was `http://`, as the OPS documentation
still prints it. Sending Basic auth and a bearer token over cleartext puts both
on the wire in base64. It is `https://` at source now, the connector still
upgrades a cleartext base as defence in depth, and
`test_no_registry_api_base_is_plain_http` fails if any entry regresses.

## Credentials

Keys live in the environment, or in a gitignored `.env` at the repo root:

```bash
cp .env.example .env && chmod 600 .env   # then fill in what you have
.venv/bin/python scripts/verify_keys.py  # one live call per credential
```

**The real environment always wins over `.env`.** A stale file beating an
explicit `NYT_API_KEY=... python -m crawler.cli` would not raise anything — the
request would succeed against the wrong account, which is the worst kind of bug
to chase. CI injecting secrets as real environment variables gets the same
guarantee for free.

Loading happens at the two points where credentials are *read*
(`sources.present_keys()` and `connectors.base.credential()`), not in each
`main()`. There is no single entry point here — a crawl CLI, `run_research()`
called as a library by the `/research` skill, and three scripts — and wiring it
per-entry-point is a design where the fifth one silently cannot see `.env`.

No credential value ever reaches a log, an error message, a URL or a `repr`;
`LoadResult` carries variable *names* only. `tests/test_credentials.py` pins
that with a sentinel.

### Getting the free keys

All four require an account you create yourself — a password you set, email
verification, and terms accepted in your name.

| Source | Variables | Free tier |
|---|---|---|
| [Companies House](https://developer.company-information.service.gov.uk/) | `COMPANIES_HOUSE_KEY` | 600 req / 5 min |
| [NYT](https://developer.nytimes.com/) | `NYT_API_KEY` | enable **Article Search** on the app |
| [Adzuna](https://developer.adzuna.com/signup) | `ADZUNA_APP_ID` **+** `ADZUNA_APP_KEY` | both required |
| [EPO OPS](https://developers.epo.org/) | `EPO_OPS_KEY` **+** `EPO_OPS_SECRET` | 4 GB **per week** |

`verify_keys.py` classifies each outcome rather than printing pass/fail: a
missing key, a *partial* credential naming the absent half, a rejected key, an
app whose API product was never enabled, a rate limit, and "200 but the shape
we parse changed" — which it reports as *our* bug. Absent keys exit 0; only a
credential that is present and broken exits non-zero, so it works as a
pre-flight. The EPO probe stops at the OAuth token exchange, which proves the
credential while spending zero bytes of the 4 GB quota.

## Firecrawl as an alternative transport

`HttpFetcher` sees what `curl` sees: no JavaScript, no PDF text. That is enough
for a large slice of the useful web — Apple's newsroom ships JSON-LD in the
served HTML, GOV.UK is server-rendered — and when it is enough it is faster,
free and auditable end to end.

For the rest, `--fetcher firecrawl` routes the fetch through
[Firecrawl](https://firecrawl.dev), which renders in a real browser and parses
PDFs:

```bash
.venv/bin/python -m crawler.cli https://example.com/spa \
    --fetcher firecrawl --firecrawl-max-credits 50
```

**robots.txt and politeness do not move.** `crawl.py` evaluates robots and
acquires the per-host token bucket *before* calling any fetcher, so a URL the
orchestrator declines is a URL Firecrawl is never asked for.
`test_robots_denied_url_never_reaches_firecrawl` re-proves the WSJ property
against this transport: zero requests sent, zero credits spent.

That redundancy is deliberate. Firecrawl's README says it respects robots.txt;
its scrape-endpoint reference does not mention robots.txt at all. Either way it
is a third-party claim about a closed system. This project's guarantee is a
guarantee because *we* evaluate the rule — delegating it would turn a verified
property into a promise.

Three choices worth knowing:

- **`formats: ["rawHtml"]`, never `"html"`.** Firecrawl's `html` is *cleaned*,
  and the cleaning strips `<script>`, `<style>`, `<noscript>`, `<meta>` and
  `<head>` — which deletes `<script type="application/ld+json">` and the `og:`
  meta tags, rungs one and two of the three-rung ladder in `parser.py`.
  Extraction would not error; it would quietly fall back to DOM scraping and
  get worse.
- **`maxAge: 0`, not Firecrawl's default of two days.** Otherwise a cached body
  gets stamped with a fresh `fetched_at`, which corrupts both report dates and
  the change-rate estimator in `schedule.py`. Caching stays available via
  `--firecrawl-max-age`; it just has to be asked for.
- **Credits are money.** One per page, against a free tier of ~1,000/month. So
  it is opt-in per run, never default, `--firecrawl-max-credits` stops the
  crawl rather than draining an account, and the run summary reports what was
  billed. A 402 is its own non-retryable error kind — the one failure that will
  not fix itself.

### One thing still unverified

Firecrawl documents `rawHtml` as "unmodified HTML as received from the page"
without saying whether that is captured before or after JavaScript runs. The
existence of a separate `rawBase64` format, documented as the "original HTTP
response body", implies `rawHtml` is the rendered DOM — otherwise the two would
be the same thing. That is an inference, not a measurement.

It is cheaply decidable, so there is an instrument rather than an assumption:

```bash
.venv/bin/python scripts/firecrawl_probe.py
```

`quotes.toscrape.com/js/` serves zero `.quote` nodes over HTTP and ten after
rendering. The probe fetches it both ways and prints which case holds, for one
credit. Run it before trusting this transport on a JS-heavy target.
