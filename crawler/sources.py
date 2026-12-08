"""Source registry and access router.

The premise of this module is a distinction the rest of the crawler does not
make, and which every "just crawl it" research tool gets wrong:

    robots.txt permission, HTTP accessibility, and legal/ToS permission are
    three DIFFERENT things, and a source can pass one while failing another.

Measured on 2026-12-07, every entry below was probed live. Findings that
motivated this design:

* **SEC EDGAR** returned 403 to a browser-spoofed User-Agent and 200 to a
  descriptive one. Their published fair-access policy wants a declarative UA
  with a contact. So a 403 is not always a refusal -- sometimes it is a
  correctly-enforced identification requirement, and spoofing Chrome is what
  breaks it.
* **Crunchbase, Dealroom, PitchBook** all return robots-allowed paths and then
  403 at the edge. Bot detection, not robots. Their sanctioned route is a paid
  API, so the registry records that instead of pretending a crawl would work.
* **FT and NYT** allow the path in robots and 403 the request. **WSJ and
  Reuters** disallow in robots outright.
* **LinkedIn** disallows in robots AND forbids scraping in its terms. There is
  no "try anyway" branch for it here.

So each source carries an `access` route naming the path that actually works.
The router prefers an official API over HTML every time: structured, stable,
sanctioned, and no bot-detection arms race.

We never attempt to defeat a block. A source that needs credentials is
reported as needing credentials, with the specific route to get them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from urllib.parse import urlsplit


class Access(str, Enum):
    """How a source should actually be reached.

    **What robots.txt does and does not govern.** robots.txt is a
    crawler-exclusion convention: it tells unattended crawlers which paths of a
    WEB SITE not to walk. It is authoritative for the `CRAWL` route and we obey
    it there without exception.

    It is not the governing instrument for a `KEYED_API` or `PAID_API` route.
    Measured example: `api.adzuna.com/robots.txt` is `Disallow: /`, yet Adzuna
    publishes that API, documents those endpoints and issues keys specifically
    to call them. Reading the blanket default as a prohibition would mean the
    provider forbids the thing it hands out credentials for. For a keyed route
    the provider's own developer terms are what bind, and the issued key is the
    permission.

    This distinction is written down because it is the one place where
    "robots said no but we proceeded" is legitimate, and that reasoning must
    never be allowed to spread. Two guard rails keep it narrow:

    * it applies ONLY to a documented API reached with a credential the
      provider issued to this operator; and
    * it never applies to `Access.BLOCKED`, and never to a `CRAWL` route.

    So WSJ, Reuters, Tracxn and LinkedIn stay unreachable regardless of any
    credential, and no HTML path is ever crawled against its robots.txt.
    """

    OPEN_API = "open_api"        # free structured API, no key
    KEYED_API = "keyed_api"      # free or paid API, needs a key
    CRAWL = "crawl"              # robots permits AND the server serves data
    PAID_API = "paid_api"        # commercial licence required
    BLOCKED = "blocked"          # robots and/or ToS forbid; do not attempt


class Authority(str, Enum):
    """Provenance tier. Ordering matters: lower sorts first in reports."""

    PRIMARY_GOV = "primary_gov"            # statute, regulator, national statistics
    PRIMARY_FILING = "primary_filing"      # company's own filed/published accounts
    PRIMARY_IP = "primary_ip"              # patent/IP registries
    PRIMARY_COMPANY = "primary_company"    # company newsroom, IR, own blog
    VERIFIED_NEWS = "verified_news"        # established newsroom with masthead
    MARKET_DATA = "market_data"            # private-market intelligence platforms
    AGGREGATOR = "aggregator"              # indexes others' work
    UNKNOWN = "unknown"

    @property
    def rank(self) -> int:
        order = [
            Authority.PRIMARY_GOV, Authority.PRIMARY_FILING, Authority.PRIMARY_IP,
            Authority.PRIMARY_COMPANY, Authority.VERIFIED_NEWS,
            Authority.MARKET_DATA, Authority.AGGREGATOR, Authority.UNKNOWN,
        ]
        return order.index(self)

    @property
    def is_primary(self) -> bool:
        return self in {
            Authority.PRIMARY_GOV, Authority.PRIMARY_FILING,
            Authority.PRIMARY_IP, Authority.PRIMARY_COMPANY,
        }


@dataclass(frozen=True, slots=True)
class Source:
    key: str
    label: str
    hosts: tuple[str, ...]
    authority: Authority
    access: Access
    note: str = ""
    api_base: str = ""
    env_key: str = ""           # primary env var holding the credential, if any
    extra_keys: tuple[str, ...] = ()
    """Additional env vars REQUIRED alongside `env_key`.

    Adzuna needs an app id as well as a key, and EPO's OAuth2
    client-credentials flow needs a secret as well as a consumer key. Without
    this, `available()` marked those sources usable the moment the single
    primary variable was set -- and the request then failed with HTTP 400,
    spending a call to discover something we already knew. A partially
    credentialled source is not available.
    """
    signup: str = ""            # where to obtain a key
    sitemaps: tuple[str, ...] = ()
    crawl_delay: float = 1.0
    methods: tuple[str, ...] = ()
    """Retrieval methods this source actually supports. Empty means "all".

    Capability is not the same as reachability, and conflating them produced a
    dishonest plan. Google Patents is reachable and crawlable, but robots
    allows only `/patent/<number>` and denies `/?q=` and `/xhr/query` -- so it
    can do LOOKUP and not SEARCH. Without this field the planner mapped a
    "patents" question to it, reported `uncovered_wants: []`, and then the
    source failed at run time: the plan claimed coverage it never had.
    """
    measured: str = ""          # what the live probe actually returned

    @property
    def usable_now(self) -> bool:
        """Can this be used with no additional credentials?"""
        return self.access in (Access.OPEN_API, Access.CRAWL)

    @property
    def needs_key(self) -> bool:
        return self.access in (Access.KEYED_API, Access.PAID_API)

    @property
    def required_keys(self) -> tuple[str, ...]:
        """Every env var that must be set for this source to work."""
        return tuple(k for k in (self.env_key, *self.extra_keys) if k)

    def missing_keys(self, present: set[str]) -> tuple[str, ...]:
        return tuple(k for k in self.required_keys if k not in present)


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------

REGISTRY: tuple[Source, ...] = (
    # ---- Open structured APIs: the best route, no key, no crawling ----
    Source(
        key="sec_edgar",
        label="SEC EDGAR (US filings + XBRL)",
        hosts=("data.sec.gov", "www.sec.gov", "efts.sec.gov"),
        authority=Authority.PRIMARY_FILING,
        access=Access.OPEN_API,
        api_base="https://data.sec.gov",
        note="Requires a DESCRIPTIVE User-Agent with a contact (set CRAWLER_CONTACT). "
             "Browser-spoofing gets 403; honest identification gets 200.",
        measured="200: Apple Inc., 1001 recent filings; XBRL concept 120 datapoints; "
                 "full-text search 60KB",
        crawl_delay=0.11,  # SEC asks for <= 10 req/s
    ),
    Source(
        key="govuk",
        label="GOV.UK (policy, statistics, announcements)",
        hosts=("www.gov.uk",),
        authority=Authority.PRIMARY_GOV,
        access=Access.OPEN_API,
        api_base="https://www.gov.uk/api",
        note="Content API returns clean JSON for any GOV.UK path; Search API "
             "supports filters. Also fully crawlable.",
        measured="200: 783KB HTML, 61KB extracted text; 1 sitemap advertised",
        sitemaps=("https://www.gov.uk/sitemap.xml",),
    ),
    Source(
        key="ons",
        label="Office for National Statistics",
        hosts=("www.ons.gov.uk", "api.ons.gov.uk"),
        authority=Authority.PRIMARY_GOV,
        access=Access.OPEN_API,
        api_base="https://api.beta.ons.gov.uk/v1",
        note="Beta API for datasets/timeseries; HTML also crawlable.",
        measured="200, robots permits, no Crawl-delay",
    ),
    Source(
        key="boe",
        label="Bank of England",
        hosts=("www.bankofengland.co.uk",),
        authority=Authority.PRIMARY_GOV,
        access=Access.CRAWL,
        measured="200, robots permits; robots advertises "
                 "/_api/sitemap/getsitemap (2.5MB, valid urlset). NOTE: the "
                 "conventional /sitemap.xml returns HTTP 500 here -- which is "
                 "why sitemap discovery reads robots.txt rather than guessing.",
        sitemaps=(),
    ),

    # ---- UK company registry: free API, key required ----
    Source(
        key="companies_house",
        label="Companies House (UK registry + accounts)",
        hosts=("api.company-information.service.gov.uk",
               "find-and-update.company-information.service.gov.uk"),
        authority=Authority.PRIMARY_FILING,
        access=Access.KEYED_API,
        api_base="https://api.company-information.service.gov.uk",
        env_key="COMPANIES_HOUSE_KEY",
        signup="https://developer.company-information.service.gov.uk/ (free)",
        note="Free key, no cost. Covers officers, filing history, charges, "
             "accounts, and PSC data for every UK company.",
        measured="HTML 200 with 1.7KB extracted; API is the better route",
    ),

    # ---- Patents / IP ----
    Source(
        key="google_patents",
        label="Google Patents",
        hosts=("patents.google.com",),
        authority=Authority.PRIMARY_IP,
        access=Access.CRAWL,
        methods=("patent",),
        note="LOOKUP ONLY. robots allows /patent/<number> but denies both "
             "/?q= and /xhr/query, so patent SEARCH has no permitted route "
             "here -- use EPO OPS (needs a key) or BigQuery "
             "patents-public-data for search. Full text of a known patent is "
             "in the HTML and genuinely usable.",
        measured="robots (88 bytes): Disallow /* with Allow /patent/, /advanced$, "
                 "/sitemap/, /$. Verified: /patent/US11000000B2/en ALLOW; "
                 "/?q=... DENY; /xhr/query DENY. Page: 217KB HTML, 66KB text, "
                 "zero ld+json -- title/abstract from meta, dates from DOM.",
    ),
    Source(
        key="epo",
        label="EPO Espacenet / OPS",
        hosts=("worldwide.espacenet.com", "ops.epo.org"),
        authority=Authority.PRIMARY_IP,
        access=Access.KEYED_API,
        # HTTPS, not the http:// the OPS docs still print. Basic auth and a
        # bearer token over cleartext would put both on the wire in base64.
        api_base="https://ops.epo.org/3.2",
        env_key="EPO_OPS_KEY",
        extra_keys=("EPO_OPS_SECRET",),
        signup="https://developers.epo.org/ (free tier)",
        note="Espacenet HTML is a JS app; OPS is the real route. Supports "
             "assignee-by-location queries.",
        measured="robots permits the search path; HTML is client-rendered",
    ),

    # ---- Hiring signal ----
    Source(
        key="adzuna",
        label="Adzuna (UK job postings)",
        hosts=("api.adzuna.com", "www.adzuna.co.uk"),
        authority=Authority.MARKET_DATA,
        access=Access.KEYED_API,
        api_base="https://api.adzuna.com/v1/api",
        env_key="ADZUNA_APP_KEY",
        extra_keys=("ADZUNA_APP_ID",),
        signup="https://developer.adzuna.com/ (free tier)",
        note="Hiring volume by role and location is a leading indicator of "
             "local expansion. The HTML search path is bot-protected.",
        measured="/jobs/search -> 403 (CloudFront); www.adzuna.co.uk/robots.txt "
                 "itself returns 403 so their crawler policy is unreadable; "
                 "api.adzuna.com -> 400 'missing key' (API exists, key works); "
                 "api.adzuna.com/robots.txt is 'Disallow: /' -- a blanket default "
                 "on the API host, which does not govern keyed API use (see Access)",
    ),

    # ---- News ----
    Source(
        key="ft",
        label="Financial Times",
        hosts=("www.ft.com",),
        authority=Authority.VERIFIED_NEWS,
        access=Access.PAID_API,
        env_key="FT_API_KEY",
        signup="https://developer.ft.com/",
        note="robots ALLOWS /content/ with Crawl-delay 1, but the edge returns "
             "403 to non-browser clients and article bodies are paywalled. "
             "Headline/metadata only even when it serves.",
        measured="robots: allow, Crawl-delay 1.0; HTTP 403 on /content/",
        crawl_delay=1.0,
    ),
    Source(
        key="nyt",
        label="New York Times",
        hosts=("www.nytimes.com", "api.nytimes.com"),
        authority=Authority.VERIFIED_NEWS,
        access=Access.KEYED_API,
        api_base="https://api.nytimes.com/svc",
        env_key="NYT_API_KEY",
        signup="https://developer.nytimes.com/ (free tier)",
        note="robots allows and the edge 403s, but NYT publishes a free "
             "Article Search API -- the sanctioned route.",
        measured="robots: allow, 25 sitemaps; HTTP 403 on /section/technology",
    ),
    Source(
        key="wsj",
        label="Wall Street Journal",
        hosts=("www.wsj.com",),
        authority=Authority.VERIFIED_NEWS,
        access=Access.BLOCKED,
        note="robots.txt is Disallow: / for every agent not on its allowlist "
             "(Googlebot, bingbot, Applebot and similar). No crawl route exists. "
             "Access is via a Dow Jones content licence.",
        measured="robots: DENY on / and /articles/*; 12 sitemaps advertised "
                 "but all disallowed to us",
    ),
    Source(
        key="reuters",
        label="Reuters",
        hosts=("www.reuters.com",),
        authority=Authority.VERIFIED_NEWS,
        access=Access.BLOCKED,
        note="robots.txt disallows our agent. Licensed via Reuters Connect.",
        measured="robots: DENY; 14 sitemaps advertised but disallowed",
    ),

    # ---- Private-market intelligence: all commercial ----
    Source(
        key="crunchbase",
        label="Crunchbase",
        hosts=("www.crunchbase.com", "api.crunchbase.com"),
        authority=Authority.MARKET_DATA,
        access=Access.PAID_API,
        api_base="https://api.crunchbase.com/api/v4",
        env_key="CRUNCHBASE_KEY",
        signup="https://data.crunchbase.com/docs (paid)",
        note="robots allows the org path; the edge 403s every non-browser client.",
        measured="robots: allow; HTTP 403, 0 chars extracted",
    ),
    Source(
        key="dealroom",
        label="Dealroom",
        hosts=("app.dealroom.co", "dealroom.co"),
        authority=Authority.MARKET_DATA,
        access=Access.PAID_API,
        env_key="DEALROOM_KEY",
        signup="https://dealroom.co/ (paid; API on request)",
        note="Strong on European/London ecosystem filters. App is a "
             "login-gated SPA.",
        measured="robots: allow; HTTP 403, 0 chars extracted",
    ),
    Source(
        key="pitchbook",
        label="PitchBook",
        hosts=("pitchbook.com",),
        authority=Authority.MARKET_DATA,
        access=Access.PAID_API,
        env_key="PITCHBOOK_KEY",
        signup="https://pitchbook.com/ (enterprise)",
        measured="robots: allow; HTTP 403, 0 chars extracted",
    ),
    Source(
        key="beauhurst",
        label="Beauhurst (UK high-growth private companies)",
        hosts=("www.beauhurst.com",),
        authority=Authority.MARKET_DATA,
        access=Access.PAID_API,
        env_key="BEAUHURST_KEY",
        signup="https://www.beauhurst.com/ (paid)",
        note="Best UK coverage for spinouts, grants and local clusters. Public "
             "pages serve almost no data.",
        measured="HTTP 200 but only 377 chars extracted -- paywalled stub",
    ),
    Source(
        key="tracxn",
        label="Tracxn",
        hosts=("tracxn.com",),
        authority=Authority.MARKET_DATA,
        access=Access.BLOCKED,
        env_key="TRACXN_KEY",
        signup="https://tracxn.com/ (paid)",
        note="robots.txt disallows our agent.",
        measured="robots: DENY",
    ),
    Source(
        key="linkedin",
        label="LinkedIn / Talent Insights",
        hosts=("www.linkedin.com",),
        authority=Authority.MARKET_DATA,
        access=Access.BLOCKED,
        note="robots.txt disallows, and the user agreement separately prohibits "
             "scraping. Talent Insights is a paid product with no crawl route. "
             "There is no configuration of this crawler that may target it.",
        measured="robots: DENY",
    ),
)

BY_KEY: dict[str, Source] = {s.key: s for s in REGISTRY}

_HOST_INDEX: dict[str, Source] = {}
for _s in REGISTRY:
    for _h in _s.hosts:
        _HOST_INDEX[_h] = _s


# --------------------------------------------------------------------------
# Lookup and routing
# --------------------------------------------------------------------------


def classify(url: str) -> Source | None:
    """Find the registry entry governing `url`, matching parent domains too."""
    host = (urlsplit(url).netloc or url).lower().split("@")[-1].split(":")[0]
    if host in _HOST_INDEX:
        return _HOST_INDEX[host]
    parts = host.split(".")
    for i in range(1, len(parts) - 1):
        cand = ".".join(parts[i:])
        for known, src in _HOST_INDEX.items():
            if known == cand or known.endswith("." + cand):
                return src
    return None


def authority_of(url: str) -> Authority:
    """Authority tier for any URL, with heuristics outside the registry.

    The heuristics are deliberately conservative: an unknown host is UNKNOWN,
    not VERIFIED_NEWS. Over-claiming provenance is the one failure mode that
    makes a research tool actively harmful.
    """
    src = classify(url)
    if src is not None:
        return src.authority
    host = (urlsplit(url).netloc or "").lower()
    if host.endswith((".gov", ".gov.uk", ".mil")) or ".gov." in host:
        return Authority.PRIMARY_GOV
    if host.endswith((".europa.eu", ".un.org", ".int")):
        return Authority.PRIMARY_GOV
    if host.endswith((".ac.uk", ".edu")):
        return Authority.PRIMARY_GOV
    if any(host.endswith(h) for h in ("arxiv.org", "pubmed.ncbi.nlm.nih.gov",
                                      "doi.org", "nature.com", "science.org")):
        return Authority.PRIMARY_GOV
    return Authority.UNKNOWN


def available(*, keys_present: set[str] | None = None) -> list[Source]:
    """Sources usable right now, best route first.

    `keys_present` names env vars that are actually set, so a keyed source
    becomes available once its credential exists.
    """
    keys = keys_present or set()
    out = [
        s for s in REGISTRY
        if s.usable_now or (
            s.needs_key
            and s.access is not Access.BLOCKED
            and s.required_keys
            and not s.missing_keys(keys)
        )
    ]
    return sorted(out, key=lambda s: (s.authority.rank, s.key))


def unavailable(*, keys_present: set[str] | None = None) -> list[Source]:
    keys = keys_present or set()
    out = [s for s in REGISTRY if s not in set(available(keys_present=keys))]
    return sorted(out, key=lambda s: (s.authority.rank, s.key))


def present_keys(env: dict[str, str] | None = None) -> set[str]:
    """Which credential variables are actually set.

    With `env` omitted this reads the process environment, seeding it from
    `.env` first (once per process; a real environment variable always wins).
    Passing `env` explicitly skips that entirely -- the caller is being
    explicit, so a `.env` file on the machine running the tests must not be
    able to change the answer.
    """
    import os

    if env is None:
        from crawler.credentials import ensure_env_loaded

        ensure_env_loaded()
    e = env if env is not None else dict(os.environ)
    wanted = {k for s in REGISTRY for k in s.required_keys}
    return {k for k in wanted if e.get(k, "").strip()}


def robots_governs(source: Source) -> bool:
    """Whether robots.txt is the binding instrument for this source's route.

    True for `CRAWL` (and for anything we would consider crawling). False for
    keyed/paid APIs, where the provider's developer terms and the issued
    credential govern instead -- see `Access` for why, and for the guard rails
    that keep that exception from spreading.
    """
    return source.access in (Access.CRAWL, Access.OPEN_API, Access.BLOCKED)


def supports(source: Source, method: str) -> bool:
    """Whether `source` can serve `method`. Empty `methods` means anything."""
    return not source.methods or method in source.methods
