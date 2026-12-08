"""Tests for the four credentialed connectors.

Entirely offline. Every authenticated path runs against an `httpx.MockTransport`
injected into the connector, so no test touches the network and none needs a
real credential.

The emphasis matches reality: **no credentials exist in this environment**, so
the no-key path is the one that actually runs, and it is tested first and
hardest. The authenticated paths are tested against canned payloads shaped like
each provider's documented responses -- that verifies our request construction,
URL building and error handling, which is what we can honestly verify without
keys.

`SENTINEL_KEY` is deliberately long and distinctive so the leak tests can assert
its literal absence from every string a caller could ever see.
"""

from __future__ import annotations

import dataclasses

import base64
import json
from typing import Any, Callable

import httpx
import pytest

from crawler.connectors.base import Connector, ConnectorResult
from crawler.connectors.keyed import (
    ADZUNA_APP_ID_ENV,
    EPO_OPS_SECRET_ENV,
    AdzunaConnector,
    CompaniesHouseConnector,
    EpoOpsConnector,
    NytConnector,
    basic_auth_header,
)
from crawler.sources import BY_KEY

SENTINEL_KEY = "SECRETKEY-aaaabbbbccccdddd-0123456789"
SENTINEL_ID = "APPID-eeeeffff-9876543210"
SENTINEL_SECRET = "SECRETSECRET-gggghhhh-55556666"

ALL_ENV_VARS = (
    "COMPANIES_HOUSE_KEY",
    "NYT_API_KEY",
    "ADZUNA_APP_KEY",
    ADZUNA_APP_ID_ENV,
    "EPO_OPS_KEY",
    EPO_OPS_SECRET_ENV,
)


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every relevant env var before each test.

    Autouse and unconditional: a developer who happens to have a real
    `NYT_API_KEY` exported must get the same results as CI, and a test that
    silently started using a live key would be both non-deterministic and a way
    to spend someone's quota.
    """
    for name in ALL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class Recorder:
    """A fake transport that records requests and replies from a script.

    `handler` maps a request to `(status, body)`; bodies are strings so a test
    can return deliberately malformed JSON.
    """

    def __init__(self, handler: Callable[[httpx.Request], tuple[int, str]]) -> None:
        self._handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self._handler(request)
        return httpx.Response(
            status, content=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def count(self) -> int:
        return len(self.requests)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


def canned(status: int, payload: Any) -> Recorder:
    """A transport that answers every request identically."""
    body = payload if isinstance(payload, str) else json.dumps(payload)
    return Recorder(lambda _r: (status, body))


async def _noop_sleep(_seconds: float) -> None:
    """Replaces `asyncio.sleep` so retry backoff costs no wall-clock time."""
    return None


def connector_kwargs(rec: Recorder) -> dict[str, Any]:
    return {"transport": rec.transport, "sleep": _noop_sleep}


# Canned payloads shaped like each provider's documented responses.

CH_SEARCH = {
    "total_results": 2,
    "items": [
        {
            "company_number": "12345678",
            "title": "ACME WIDGETS LTD",
            "company_status": "active",
            "company_type": "ltd",
            "date_of_creation": "2019-07-01",
            "address_snippet": "1 High Street, Bristol, BS1 1AA",
            "kind": "searchresults#company",
        },
        {
            "company_number": "SC999999",
            "title": "ACME NORTH LTD",
            "company_status": "dissolved",
            "date_of_creation": "2011-02-03",
            "address_snippet": "2 Royal Mile, Edinburgh",
        },
    ],
}

CH_COMPANY = {
    "company_name": "ACME WIDGETS LTD",
    "company_number": "12345678",
    "company_status": "active",
    "type": "ltd",
    "date_of_creation": "2019-07-01",
    "jurisdiction": "england-wales",
    "sic_codes": ["62012"],
    "registered_office_address": {
        "address_line_1": "1 High Street",
        "locality": "Bristol",
        "postal_code": "BS1 1AA",
        "country": "England",
    },
    "has_charges": False,
    "accounts": {"next_due": "2026-03-31"},
}

CH_OFFICERS = {
    "total_results": 1,
    "items": [
        {
            "name": "SMITH, Jane",
            "officer_role": "director",
            "appointed_on": "2019-07-01",
            "nationality": "British",
            "occupation": "Engineer",
            "country_of_residence": "England",
            "address": {"locality": "Bristol"},
        }
    ],
}

CH_FILINGS = {
    "total_count": 1,
    "items": [
        {
            "transaction_id": "MzM0",
            "category": "accounts",
            "type": "AA",
            "date": "2025-09-30",
            "description": "Accounts for a small company made up to 31 March 2025",
            "pages": 12,
            "paper_filed": False,
        }
    ],
}

NYT_SEARCH = {
    "status": "OK",
    "response": {
        "meta": {"hits": 97, "offset": 0},
        "docs": [
            {
                "web_url": "https://www.nytimes.com/2026/03/04/technology/chips-uk.html",
                "headline": {"main": "Britain Bets on Chips"},
                "abstract": "A new fab in Wales.",
                "snippet": "A new fab in Wales.",
                "lead_paragraph": "The government said on Tuesday...",
                "pub_date": "2026-03-04T09:00:05+0000",
                "byline": {"original": "By A Reporter"},
                "section_name": "Technology",
                "news_desk": "Business",
                "document_type": "article",
                "type_of_material": "News",
                "word_count": 1200,
                "_id": "nyt://article/abc-123",
            }
        ],
    },
}

ADZUNA_SEARCH = {
    "count": 4821,
    "mean": 52000.5,
    "results": [
        {
            "id": "4455667788",
            "redirect_url": "https://www.adzuna.co.uk/jobs/land/ad/4455667788",
            "title": "Senior Data Engineer",
            "description": "Build pipelines in Bristol.",
            "created": "2026-03-01T10:11:12Z",
            "company": {"display_name": "ACME Widgets"},
            "location": {"display_name": "Bristol", "area": ["UK", "South West", "Bristol"]},
            "category": {"label": "IT Jobs"},
            "contract_type": "permanent",
            "contract_time": "full_time",
            "salary_min": 60000,
            "salary_max": 75000,
            "salary_is_predicted": "0",
        }
    ],
}

EPO_SEARCH = {
    "ops:world-patent-data": {
        "ops:biblio-search": {
            "@total-result-count": "2",
            "ops:search-result": {
                "ops:publication-reference": [
                    {
                        "@family-id": "67890",
                        "@system": "ops.epo.org",
                        "document-id": {
                            "country": {"$": "US"},
                            "doc-number": {"$": "11000000"},
                            "kind": {"$": "B2"},
                        },
                    },
                    {
                        "@family-id": "67891",
                        "document-id": {
                            "country": {"$": "EP"},
                            "doc-number": {"$": "3621546"},
                            "kind": {"$": "A1"},
                        },
                    },
                ]
            },
        }
    }
}


def epo_handler(
    *,
    search_status: int = 200,
    search_body: Any = EPO_SEARCH,
    expires_in: Any = "1200",
    token_value: str = "TOKEN-AAA",
) -> Recorder:
    """Transport that serves `/auth/accesstoken` and the search path.

    Token values are suffixed per call so a test can tell a reused token from a
    freshly minted one.
    """
    state = {"tokens": 0}

    def handler(request: httpx.Request) -> tuple[int, str]:
        if request.url.path.endswith("/auth/accesstoken"):
            state["tokens"] += 1
            return 200, json.dumps(
                {
                    "access_token": f"{token_value}-{state['tokens']}",
                    "expires_in": expires_in,
                    "token_type": "BearerToken",
                }
            )
        body = search_body if isinstance(search_body, str) else json.dumps(search_body)
        return search_status, body

    return Recorder(handler)


class FakeClock:
    """A monotonic clock a test can advance by hand."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# --------------------------------------------------------------------------
# 1. The no-key path -- the path that actually runs today
# --------------------------------------------------------------------------

NO_KEY_CASES = [
    pytest.param(
        CompaniesHouseConnector, "companies_house", ["COMPANIES_HOUSE_KEY"],
        id="companies_house",
    ),
    pytest.param(NytConnector, "nyt", ["NYT_API_KEY"], id="nyt"),
    pytest.param(
        AdzunaConnector, "adzuna", ["ADZUNA_APP_ID", "ADZUNA_APP_KEY"], id="adzuna",
    ),
    pytest.param(
        EpoOpsConnector, "epo", ["EPO_OPS_KEY", "EPO_OPS_SECRET"], id="epo",
    ),
]


@pytest.mark.parametrize(("cls", "key", "env_names"), NO_KEY_CASES)
@pytest.mark.asyncio
async def test_no_key_reports_env_var_and_signup_url(
    cls: type, key: str, env_names: list[str]
) -> None:
    """With no credential: ok=False, and the reason says what to set and where.

    The reason text -- not only the structured `needs_key`/`signup` fields -- has
    to carry both, because the reason is what gets printed, logged and pasted
    into an issue by whoever has to fix it.
    """
    source = BY_KEY[key]
    rec = canned(200, {"should": "never be requested"})
    conn = cls(**connector_kwargs(rec))
    try:
        result = await conn.search("anything")
    finally:
        await conn.aclose()

    assert isinstance(result, ConnectorResult)
    assert result.ok is False
    assert result.findings == []
    assert result.count == 0

    for name in env_names:
        assert name in result.reason, f"{name} missing from reason: {result.reason!r}"

    # The signup URL itself, not just the registry field.
    url = source.signup.split()[0]
    assert url.startswith("http")
    assert url in result.reason

    # Structured fields stay populated for programmatic callers.
    assert result.needs_key == source.env_key
    assert result.signup == source.signup

    # Nothing was requested: we never speculatively call an API without a key.
    assert rec.count == 0


@pytest.mark.asyncio
async def test_adzuna_names_both_variables_when_only_the_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two-variable friction, made explicit.

    `sources.present_keys()` considers Adzuna ready once `ADZUNA_APP_KEY` is
    set, because `Source.env_key` holds exactly one name. Adzuna needs an
    `app_id` too, so the connector re-checks and names the one still missing
    rather than issuing a request that returns HTTP 400.
    """
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("data engineer")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert ADZUNA_APP_ID_ENV in result.reason
    assert rec.count == 0
    # And the key that *was* set must not appear in the complaint.
    assert SENTINEL_KEY not in result.reason


@pytest.mark.asyncio
async def test_epo_names_secret_when_only_consumer_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same single-`env_key` friction for EPO's OAuth2 client-credentials pair."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    rec = epo_handler()
    conn = EpoOpsConnector(**connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is False
    assert EPO_OPS_SECRET_ENV in result.reason
    assert rec.count == 0


@pytest.mark.asyncio
async def test_epo_accepts_key_and_secret_combined_in_one_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`EPO_OPS_KEY="key:secret"` works, since the portal shows them as a pair."""
    monkeypatch.setenv("EPO_OPS_KEY", f"{SENTINEL_KEY}:{SENTINEL_SECRET}")
    rec = epo_handler()
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is True
    assert conn.auth_calls == 1
    auth = rec.requests[0]
    decoded = base64.b64decode(
        auth.headers["Authorization"].removeprefix("Basic ")
    ).decode()
    assert decoded == f"{SENTINEL_KEY}:{SENTINEL_SECRET}"


@pytest.mark.parametrize(("cls", "key", "env_names"), NO_KEY_CASES)
@pytest.mark.asyncio
async def test_no_key_path_never_raises_from_any_public_method(
    cls: type, key: str, env_names: list[str]
) -> None:
    """Every public method degrades to a ConnectorResult, not an exception."""
    rec = canned(200, {})
    conn = cls(**connector_kwargs(rec))
    calls: list[Any] = [conn.search("q")]
    if isinstance(conn, CompaniesHouseConnector):
        calls += [
            conn.company("12345678"),
            conn.officers("12345678"),
            conn.filing_history("12345678", "accounts"),
        ]
    if isinstance(conn, AdzunaConnector):
        calls.append(conn.counts("data engineer", "Bristol"))
    try:
        for coro in calls:
            result = await coro
            assert isinstance(result, ConnectorResult)
            assert result.ok is False
            assert result.reason
    finally:
        await conn.aclose()
    assert rec.count == 0


# --------------------------------------------------------------------------
# 2. Credentials never leak
# --------------------------------------------------------------------------

LEAK_CASES = [
    pytest.param(
        CompaniesHouseConnector, {"COMPANIES_HOUSE_KEY": SENTINEL_KEY}, id="companies_house",
    ),
    pytest.param(NytConnector, {"NYT_API_KEY": SENTINEL_KEY}, id="nyt"),
    pytest.param(
        AdzunaConnector,
        {"ADZUNA_APP_KEY": SENTINEL_KEY, ADZUNA_APP_ID_ENV: SENTINEL_ID},
        id="adzuna",
    ),
    pytest.param(
        EpoOpsConnector,
        {"EPO_OPS_KEY": SENTINEL_KEY, EPO_OPS_SECRET_ENV: SENTINEL_SECRET},
        id="epo",
    ),
]


@pytest.mark.parametrize(("cls", "env"), LEAK_CASES)
@pytest.mark.parametrize("status", [401, 403, 429, 500])
@pytest.mark.asyncio
async def test_credential_never_appears_in_reason_or_repr_on_failure(
    cls: type, env: dict[str, str], status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No failure path may echo a credential.

    Checked against `reason` and `repr(result)` for every rejection status. The
    401/403 branch is the dangerous one: the natural phrasing of "your key was
    refused" is to quote the key.
    """
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    rec = canned(status, {"error": "nope"})
    conn = cls(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    haystacks = [result.reason, repr(result), str(result)]
    for secret in env.values():
        for hay in haystacks:
            assert secret not in hay, f"{cls.__name__} leaked a credential in {hay!r}"


@pytest.mark.parametrize(("cls", "env"), LEAK_CASES)
@pytest.mark.asyncio
async def test_credential_never_appears_when_the_transport_itself_fails(
    cls: type, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transport exception is the sneakiest leak: httpx error text can embed
    the request URL, and for NYT and Adzuna the URL *is* the secret."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    def explode(request: httpx.Request) -> httpx.Response:
        # Mimic an httpx error whose message quotes the full URL, key included.
        raise httpx.ConnectError(f"connection failed for {request.url}")

    conn = cls(transport=httpx.MockTransport(explode), sleep=_noop_sleep)
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    for secret in env.values():
        assert secret not in result.reason
        assert secret not in repr(result)


@pytest.mark.asyncio
async def test_nyt_redacts_the_api_key_from_raw_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NYT's key travels in the query string, so `raw_endpoint` must be redacted.

    This is the one connector where a *successful* result could leak: the
    request URL is recorded as provenance and the key is a query parameter.
    """
    monkeypatch.setenv("NYT_API_KEY", SENTINEL_KEY)
    rec = canned(200, NYT_SEARCH)
    conn = NytConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("chips", limit=1)
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 1
    finding = result.findings[0]

    # The key really was sent (otherwise we are testing nothing)...
    assert SENTINEL_KEY in str(rec.requests[0].url)
    # ...and really is absent from everything we keep or show.
    assert SENTINEL_KEY not in finding.raw_endpoint
    assert "api-key=%2A%2A%2A" in finding.raw_endpoint or "api-key=***" in finding.raw_endpoint
    assert SENTINEL_KEY not in repr(finding)
    assert SENTINEL_KEY not in repr(result)
    assert SENTINEL_KEY not in result.reason


@pytest.mark.asyncio
async def test_adzuna_redacts_both_credentials_from_raw_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("data engineer", where="Bristol")
    finally:
        await conn.aclose()

    assert result.ok is True
    finding = result.findings[0]
    assert SENTINEL_KEY in str(rec.requests[0].url)
    for secret in (SENTINEL_KEY, SENTINEL_ID):
        assert secret not in finding.raw_endpoint
        assert secret not in repr(finding)


@pytest.mark.asyncio
async def test_epo_bearer_token_never_leaks_into_a_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The minted token is a credential too, so it is scrubbed like the rest."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    token = "TOKENVALUE-abcdef123456"
    rec = epo_handler(search_status=500, token_value=token)
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is False
    assert token not in result.reason
    assert SENTINEL_KEY not in result.reason
    assert SENTINEL_SECRET not in result.reason


# --------------------------------------------------------------------------
# 3. Companies House Basic auth: key as username, EMPTY password
# --------------------------------------------------------------------------


def test_basic_auth_header_encodes_key_with_an_empty_password() -> None:
    """`base64("<key>:")` -- the trailing colon with nothing after it.

    Asserted on the actual bytes rather than by round-tripping through httpx,
    because this is the single detail people get wrong: sending the key as the
    *password* yields a 401 indistinguishable from a bad key.
    """
    header = basic_auth_header(SENTINEL_KEY, "")
    assert header.startswith("Basic ")
    token = header.removeprefix("Basic ")
    raw = base64.b64decode(token)

    assert raw == f"{SENTINEL_KEY}:".encode()
    assert raw.endswith(b":")
    assert raw.split(b":") == [SENTINEL_KEY.encode(), b""]
    # Explicitly NOT the other way round.
    assert raw != f":{SENTINEL_KEY}".encode()
    assert base64.b64encode(f"{SENTINEL_KEY}:".encode()).decode() == token


@pytest.mark.asyncio
async def test_companies_house_sends_basic_auth_with_empty_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same assertion at the wire level: what the server actually receives."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    rec = canned(200, CH_SEARCH)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("acme", limit=2)
    finally:
        await conn.aclose()

    assert result.ok is True
    assert rec.count == 1
    header = rec.requests[0].headers["Authorization"]
    raw = base64.b64decode(header.removeprefix("Basic "))

    username, _, password = raw.partition(b":")
    assert username == SENTINEL_KEY.encode()
    assert password == b"", "Companies House requires an EMPTY password"
    assert raw == f"{SENTINEL_KEY}:".encode()

    # The key must not have been put anywhere else instead or as well.
    assert SENTINEL_KEY not in str(rec.requests[0].url)


# --------------------------------------------------------------------------
# 4. Human-openable Finding.url -- exact strings
# --------------------------------------------------------------------------

CH_WEB = "https://find-and-update.company-information.service.gov.uk"


@pytest.mark.asyncio
async def test_companies_house_urls_are_the_human_facing_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never the `api.` host: it answers only to a credentialed client, so an
    API URL in a citation is not something a reader can open."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)

    rec = canned(200, CH_SEARCH)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        search = await conn.search("acme", limit=2)
    finally:
        await conn.aclose()
    assert [f.url for f in search.findings] == [
        f"{CH_WEB}/company/12345678",
        f"{CH_WEB}/company/SC999999",
    ]

    rec = canned(200, CH_COMPANY)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        profile = await conn.company("12345678")
    finally:
        await conn.aclose()
    assert profile.findings[0].url == f"{CH_WEB}/company/12345678"

    rec = canned(200, CH_OFFICERS)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        officers = await conn.officers("12345678")
    finally:
        await conn.aclose()
    assert officers.findings[0].url == f"{CH_WEB}/company/12345678/officers"

    rec = canned(200, CH_FILINGS)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        filings = await conn.filing_history("12345678", "accounts")
    finally:
        await conn.aclose()
    assert filings.findings[0].url == f"{CH_WEB}/company/12345678/filing-history"

    # The API endpoint is kept for debugging, but never as the citation.
    assert "api.company-information" in filings.findings[0].raw_endpoint
    assert "api.company-information" not in filings.findings[0].url


def test_companies_house_url_helpers_normalise_the_number() -> None:
    assert (
        CompaniesHouseConnector.company_url(" sc999999 ")
        == f"{CH_WEB}/company/SC999999"
    )
    assert (
        CompaniesHouseConnector.officers_url("12345678")
        == f"{CH_WEB}/company/12345678/officers"
    )
    assert (
        CompaniesHouseConnector.filing_history_url("12345678")
        == f"{CH_WEB}/company/12345678/filing-history"
    )


@pytest.mark.asyncio
async def test_companies_house_requests_the_documented_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request construction, which is what we can verify without a key."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)

    rec = canned(200, CH_SEARCH)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        await conn.search("acme widgets", limit=5)
    finally:
        await conn.aclose()
    url = rec.requests[0].url
    assert url.host == "api.company-information.service.gov.uk"
    assert url.path == "/search/companies"
    assert dict(url.params)["q"] == "acme widgets"
    assert dict(url.params)["items_per_page"] == "5"

    rec = canned(200, CH_FILINGS)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        await conn.filing_history("12345678", "accounts")
    finally:
        await conn.aclose()
    url = rec.requests[0].url
    assert url.path == "/company/12345678/filing-history"
    assert dict(url.params)["category"] == "accounts"


@pytest.mark.asyncio
async def test_nyt_finding_url_is_the_article_web_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NYT_API_KEY", SENTINEL_KEY)
    rec = canned(200, NYT_SEARCH)
    conn = NytConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("chips", limit=1)
    finally:
        await conn.aclose()

    assert result.findings[0].url == (
        "https://www.nytimes.com/2026/03/04/technology/chips-uk.html"
    )
    assert result.findings[0].title == "Britain Bets on Chips"
    assert result.findings[0].published == "2026-03-04T09:00:05+0000"
    assert result.findings[0].fields["author"] == "By A Reporter"


@pytest.mark.asyncio
async def test_nyt_passes_date_window_and_fq_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`begin_date`/`end_date` are YYYYMMDD and `fq` is verbatim Lucene."""
    monkeypatch.setenv("NYT_API_KEY", SENTINEL_KEY)
    rec = canned(200, NYT_SEARCH)
    conn = NytConnector(**connector_kwargs(rec))
    try:
        await conn.search(
            "semiconductors",
            limit=1,
            begin_date="20260101",
            end_date="20260331",
            fq='news_desk:("Business") AND glocations:("London")',
            sort="newest",
        )
    finally:
        await conn.aclose()

    params = dict(rec.requests[0].url.params)
    assert params["q"] == "semiconductors"
    assert params["begin_date"] == "20260101"
    assert params["end_date"] == "20260331"
    assert params["fq"] == 'news_desk:("Business") AND glocations:("London")'
    assert params["sort"] == "newest"
    assert params["api-key"] == SENTINEL_KEY
    assert rec.requests[0].url.path == "/svc/search/v2/articlesearch.json"


@pytest.mark.asyncio
async def test_adzuna_finding_url_is_the_posting_redirect_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("data engineer", where="Bristol", limit=10)
    finally:
        await conn.aclose()

    assert result.findings[0].url == (
        "https://www.adzuna.co.uk/jobs/land/ad/4455667788"
    )
    assert result.findings[0].fields["company"] == "ACME Widgets"
    assert result.findings[0].fields["location"] == "Bristol"

    url = rec.requests[0].url
    assert url.path == "/v1/api/jobs/gb/search/1"
    params = dict(url.params)
    assert params["what"] == "data engineer"
    assert params["where"] == "Bristol"
    assert params["app_id"] == SENTINEL_ID
    assert params["app_key"] == SENTINEL_KEY


def test_adzuna_search_url_helper_is_exact() -> None:
    assert AdzunaConnector.search_url("data engineer", "Bristol") == (
        "https://www.adzuna.co.uk/search?q=data+engineer&loc=Bristol"
    )
    assert AdzunaConnector.search_url("nurse") == (
        "https://www.adzuna.co.uk/search?q=nurse"
    )


def test_epo_espacenet_url_helper_is_exact() -> None:
    assert EpoOpsConnector.espacenet_url("US11000000B2") == (
        "https://worldwide.espacenet.com/patent/search?q=pn%3DUS11000000B2"
    )


@pytest.mark.asyncio
async def test_epo_finding_urls_are_espacenet_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPS answers only to a bearer token, so citations point at Espacenet."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    rec = epo_handler()
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="4c medical" and pa="us"', limit=10)
    finally:
        await conn.aclose()

    assert result.ok is True
    assert [f.url for f in result.findings] == [
        "https://worldwide.espacenet.com/patent/search?q=pn%3DUS11000000B2",
        "https://worldwide.espacenet.com/patent/search?q=pn%3DEP3621546A1",
    ]
    assert result.findings[0].fields["publication"] == "US11000000B2"
    assert result.findings[0].fields["family_id"] == "67890"


@pytest.mark.asyncio
async def test_epo_passes_cql_through_and_upgrades_the_scheme_to_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Credentials must never travel over plain HTTP.

    The registry's `api_base` used to be `http://` (as the OPS docs still
    print it) and this connector forced TLS to compensate. The registry is now
    `https://` at source, so this asserts the invariant that actually matters
    -- every request carrying a credential is https -- rather than the old
    workaround. The connector keeps its upgrade as defence in depth, covered by
    the next test.
    """
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    rec = epo_handler()
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    cql = 'pa="4c medical" and pd within "2019 2021"'
    try:
        await conn.search(cql, limit=5)
    finally:
        await conn.aclose()

    assert BY_KEY["epo"].api_base.startswith("https://"), (
        "the registry itself must not hand out a cleartext endpoint"
    )
    assert conn.base == "https://ops.epo.org/3.2"
    for request in rec.requests:
        assert request.url.scheme == "https", "a credential must never go over plain HTTP"

    auth, search = rec.requests
    assert auth.url.path == "/3.2/auth/accesstoken"
    assert b"grant_type=client_credentials" in auth.read()
    assert search.url.path == "/3.2/rest-services/published-data/search"
    assert dict(search.url.params)["q"] == cql
    assert search.headers["Authorization"].startswith("Bearer ")


# --------------------------------------------------------------------------
# 5. Error statuses and malformed JSON
# --------------------------------------------------------------------------

ALL_CASES = LEAK_CASES


@pytest.mark.parametrize(("cls", "env"), ALL_CASES)
@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 502, 503])
@pytest.mark.asyncio
async def test_error_statuses_degrade_to_ok_false(
    cls: type, env: dict[str, str], status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule 2 of the connector contract: degrade, never raise."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    rec = canned(status, {"fault": "whatever"})
    conn = cls(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert isinstance(result, ConnectorResult)
    assert result.ok is False
    assert result.findings == []
    assert result.reason, "a failure must explain itself"
    assert str(status) in result.reason


@pytest.mark.parametrize(("cls", "env"), ALL_CASES)
@pytest.mark.parametrize(
    "body",
    [
        pytest.param("not json at all {{{", id="garbage"),
        pytest.param("<html><body>502 Bad Gateway</body></html>", id="html-error-page"),
        pytest.param('{"truncated": ', id="truncated"),
        pytest.param("", id="empty"),
    ],
)
@pytest.mark.asyncio
async def test_malformed_json_degrades_to_ok_false(
    cls: type, env: dict[str, str], body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 200 carrying a WAF interstitial or a truncated body is an ordinary
    branch, not an exception path."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    if cls is EpoOpsConnector:
        rec = epo_handler(search_body=body)
    else:
        rec = canned(200, body)
    conn = cls(clock=FakeClock(), **connector_kwargs(rec)) if cls is EpoOpsConnector \
        else cls(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert result.findings == []
    assert result.reason


@pytest.mark.parametrize(("cls", "env"), ALL_CASES)
@pytest.mark.asyncio
async def test_json_of_the_wrong_shape_degrades_to_ok_false(
    cls: type, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid JSON of an unexpected shape must not raise either."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    payload = [1, 2, 3]  # a list where every provider documents an object
    if cls is EpoOpsConnector:
        rec = epo_handler(search_body=payload)
        conn = cls(clock=FakeClock(), **connector_kwargs(rec))
    else:
        rec = canned(200, payload)
        conn = cls(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert result.reason


@pytest.mark.asyncio
async def test_429_is_retried_twice_then_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three attempts total: the initial request plus two retries."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    rec = canned(429, {"error": "rate limited"})
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert rec.count == 3
    assert result.requests_made == 3
    assert "429" in result.reason


@pytest.mark.asyncio
async def test_401_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rejected credential is a stable answer; retrying it looks like
    credential stuffing."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    rec = canned(401, {"error": "invalid authorization"})
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is False
    assert rec.count == 1, "401 must not be retried"
    assert "COMPANIES_HOUSE_KEY" in result.reason


@pytest.mark.asyncio
async def test_transient_500_then_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries exist to ride out a blip, so prove one actually recovers."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    state = {"n": 0}

    def handler(_request: httpx.Request) -> tuple[int, str]:
        state["n"] += 1
        if state["n"] == 1:
            return 503, "{}"
        return 200, json.dumps(CH_SEARCH)

    rec = Recorder(handler)
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("acme", limit=2)
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 2
    assert rec.count == 2


# --------------------------------------------------------------------------
# 6. EPO token flow
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_epo_requests_token_once_and_reuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run touching EPO repeatedly must authenticate once, not every call."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    clock = FakeClock()
    rec = epo_handler()
    conn = EpoOpsConnector(clock=clock, **connector_kwargs(rec))
    try:
        for _ in range(3):
            result = await conn.search('pa="acme"')
            assert result.ok is True
    finally:
        await conn.aclose()

    assert conn.auth_calls == 1
    assert rec.paths().count("/3.2/auth/accesstoken") == 1
    # 1 auth + 3 searches
    assert rec.count == 4
    bearers = {
        r.headers["Authorization"]
        for r in rec.requests
        if r.url.path.endswith("/search")
    }
    assert bearers == {"Bearer TOKEN-AAA-1"}, "the same cached token every time"


@pytest.mark.asyncio
async def test_epo_refreshes_the_token_after_it_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Advancing past `expires_in` triggers exactly one more exchange."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    clock = FakeClock(start=0.0)
    rec = epo_handler(expires_in="1200")
    conn = EpoOpsConnector(clock=clock, **connector_kwargs(rec))
    try:
        first = await conn.search('pa="acme"')
        assert first.ok is True
        assert conn.auth_calls == 1

        # Still inside the window (1200s TTL, 30s skew) -> no new exchange.
        clock.advance(1100)
        await conn.search('pa="acme"')
        assert conn.auth_calls == 1

        # Past expiry -> refresh.
        clock.advance(200)
        await conn.search('pa="acme"')
        assert conn.auth_calls == 2
    finally:
        await conn.aclose()

    assert rec.paths().count("/3.2/auth/accesstoken") == 2
    bearers = [
        r.headers["Authorization"]
        for r in rec.requests
        if r.url.path.endswith("/search")
    ]
    assert bearers == ["Bearer TOKEN-AAA-1", "Bearer TOKEN-AAA-1", "Bearer TOKEN-AAA-2"]


@pytest.mark.asyncio
async def test_epo_refreshes_slightly_early_because_of_the_skew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token that expires mid-flight is worse than one refreshed a touch early."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    clock = FakeClock(start=0.0)
    rec = epo_handler(expires_in="1200")
    conn = EpoOpsConnector(clock=clock, **connector_kwargs(rec))
    try:
        await conn.search('pa="acme"')
        assert conn.auth_calls == 1
        # 1180s in: not expired, but inside the 30s skew window.
        clock.advance(1180)
        await conn.search('pa="acme"')
        assert conn.auth_calls == 2
    finally:
        await conn.aclose()


@pytest.mark.asyncio
async def test_epo_tolerates_expires_in_as_a_number_or_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPS sends `expires_in` as a string; tolerate an int and an absent field."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)

    for expires in (1200, "not-a-number", None):
        clock = FakeClock(start=0.0)
        rec = epo_handler(expires_in=expires)
        conn = EpoOpsConnector(clock=clock, **connector_kwargs(rec))
        try:
            first = await conn.search('pa="acme"')
            assert first.ok is True
            await conn.search('pa="acme"')
            assert conn.auth_calls == 1, f"expires_in={expires!r} broke caching"
        finally:
            await conn.aclose()


@pytest.mark.asyncio
async def test_epo_reauthenticates_once_on_a_401_then_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers a token revoked before its stated expiry -- one retry, not a loop."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    rec = epo_handler(search_status=401, search_body={"fault": "invalid token"})
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is False
    assert conn.auth_calls == 2, "exactly one re-auth"
    assert rec.paths().count("/3.2/auth/accesstoken") == 2
    assert "401" in result.reason


@pytest.mark.asyncio
async def test_epo_recovers_when_the_reauth_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    state = {"tokens": 0, "searches": 0}

    def handler(request: httpx.Request) -> tuple[int, str]:
        if request.url.path.endswith("/auth/accesstoken"):
            state["tokens"] += 1
            return 200, json.dumps(
                {"access_token": f"T{state['tokens']}", "expires_in": "1200"}
            )
        state["searches"] += 1
        if state["searches"] == 1:
            return 401, json.dumps({"fault": "token revoked"})
        return 200, json.dumps(EPO_SEARCH)

    rec = Recorder(handler)
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 2
    assert conn.auth_calls == 2
    searches = [r for r in rec.requests if r.url.path.endswith("/search")]
    assert searches[-1].headers["Authorization"] == "Bearer T2"


@pytest.mark.asyncio
async def test_epo_token_failure_is_reported_without_searching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused credential stops at the token step."""
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)

    def handler(request: httpx.Request) -> tuple[int, str]:
        if request.url.path.endswith("/auth/accesstoken"):
            return 401, json.dumps({"error": "invalid_client"})
        raise AssertionError("must not search without a token")

    rec = Recorder(handler)
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is False
    assert "EPO_OPS_KEY" in result.reason
    assert SENTINEL_KEY not in result.reason
    assert rec.paths() == ["/3.2/auth/accesstoken"]


@pytest.mark.asyncio
async def test_epo_token_response_without_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    rec = Recorder(lambda _r: (200, json.dumps({"token_type": "BearerToken"})))
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    try:
        result = await conn.search('pa="acme"')
    finally:
        await conn.aclose()

    assert result.ok is False
    assert "access_token" in result.reason


# --------------------------------------------------------------------------
# 7. Adzuna counts()
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adzuna_counts_returns_the_integer_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hiring volume by location is the signal, so the count must come back as
    a usable integer -- not a string, and not buried in a list of postings."""
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        result = await conn.counts("data engineer", "Bristol")
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 1
    count = result.findings[0].fields["count"]
    assert count == 4821
    assert isinstance(count, int)
    assert not isinstance(count, bool)

    assert result.findings[0].fields["what"] == "data engineer"
    assert result.findings[0].fields["where"] == "Bristol"
    # Cites a page a human can open to see the same number.
    assert result.findings[0].url == (
        "https://www.adzuna.co.uk/search?q=data+engineer&loc=Bristol"
    )


@pytest.mark.asyncio
async def test_adzuna_counts_is_cheap(monkeypatch: pytest.MonkeyPatch) -> None:
    """One request asking for a single result: callable across a grid of towns."""
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        await conn.counts("nurse", "Leeds", max_days_old=14)
    finally:
        await conn.aclose()

    assert rec.count == 1
    params = dict(rec.requests[0].url.params)
    assert params["results_per_page"] == "1"
    assert params["where"] == "Leeds"
    assert params["max_days_old"] == "14"


@pytest.mark.asyncio
async def test_adzuna_counts_rejects_a_missing_or_non_integer_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    payloads = [
        {"results": []},        # no count at all
        {"count": "4821"},      # a string, not a number
        {"count": None},
        {"count": True},        # `bool` is a subclass of `int` in Python, and a
                                # JSON `true` must not become a volume of 1
    ]
    for payload in payloads:
        rec = canned(200, payload)
        conn = AdzunaConnector(**connector_kwargs(rec))
        try:
            result = await conn.counts("x", "y")
        finally:
            await conn.aclose()
        assert result.ok is False, f"{payload!r} was accepted as a count"
        assert "count" in result.reason


@pytest.mark.asyncio
async def test_adzuna_country_is_routed_into_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_KEY", SENTINEL_KEY)
    monkeypatch.setenv(ADZUNA_APP_ID_ENV, SENTINEL_ID)
    rec = canned(200, ADZUNA_SEARCH)
    conn = AdzunaConnector(**connector_kwargs(rec))
    try:
        await conn.search("engineer", country="DE", limit=5)
    finally:
        await conn.aclose()
    assert rec.requests[0].url.path == "/v1/api/jobs/de/search/1"


# --------------------------------------------------------------------------
# 8. Contract conformance
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [CompaniesHouseConnector, NytConnector, AdzunaConnector, EpoOpsConnector],
)
def test_satisfies_the_connector_protocol(cls: type) -> None:
    conn = cls()
    assert isinstance(conn, Connector)
    assert conn.source is BY_KEY[cls.source_key]
    assert conn.source.needs_key is True


@pytest.mark.parametrize(
    "cls",
    [CompaniesHouseConnector, NytConnector, AdzunaConnector, EpoOpsConnector],
)
@pytest.mark.asyncio
async def test_aclose_is_idempotent(cls: type) -> None:
    """A research run closes connectors in a `finally`; double-closing is normal."""
    rec = canned(200, {})
    conn = cls(**connector_kwargs(rec))
    await conn.aclose()
    await conn.aclose()


@pytest.mark.parametrize(
    "cls",
    [CompaniesHouseConnector, NytConnector, AdzunaConnector, EpoOpsConnector],
)
@pytest.mark.asyncio
async def test_findings_carry_the_registry_authority_tier(
    cls: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance is not optional: every finding carries its authority tier."""
    env = {
        CompaniesHouseConnector: {"COMPANIES_HOUSE_KEY": SENTINEL_KEY},
        NytConnector: {"NYT_API_KEY": SENTINEL_KEY},
        AdzunaConnector: {
            "ADZUNA_APP_KEY": SENTINEL_KEY, ADZUNA_APP_ID_ENV: SENTINEL_ID
        },
        EpoOpsConnector: {
            "EPO_OPS_KEY": SENTINEL_KEY, EPO_OPS_SECRET_ENV: SENTINEL_SECRET
        },
    }[cls]
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    payload = {
        CompaniesHouseConnector: CH_SEARCH,
        NytConnector: NYT_SEARCH,
        AdzunaConnector: ADZUNA_SEARCH,
        EpoOpsConnector: EPO_SEARCH,
    }[cls]

    if cls is EpoOpsConnector:
        rec = epo_handler()
        conn = cls(clock=FakeClock(), **connector_kwargs(rec))
    else:
        rec = canned(200, payload)
        conn = cls(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.findings
    source = BY_KEY[cls.source_key]
    for finding in result.findings:
        assert finding.source_key == source.key
        assert finding.authority is source.authority
        assert finding.url.startswith("https://")
        assert finding.retrieved_at is not None


@pytest.mark.asyncio
async def test_empty_result_sets_are_ok_not_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """"Nothing matched" is a successful answer; only a broken route is ok=False."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    rec = canned(200, {"total_results": 0, "items": []})
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("nonexistent company")
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 0


@pytest.mark.asyncio
async def test_items_with_junk_entries_are_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A schema surprise should cost a finding, not the run."""
    monkeypatch.setenv("COMPANIES_HOUSE_KEY", SENTINEL_KEY)
    rec = canned(
        200,
        {
            "total_results": 4,
            "items": [
                "a string",
                None,
                {"title": "NO NUMBER LTD"},
                {"company_number": "12345678", "title": "ACME WIDGETS LTD"},
            ],
        },
    )
    conn = CompaniesHouseConnector(**connector_kwargs(rec))
    try:
        result = await conn.search("acme")
    finally:
        await conn.aclose()

    assert result.ok is True
    assert result.count == 1
    assert result.findings[0].url == f"{CH_WEB}/company/12345678"


@pytest.mark.asyncio
async def test_epo_upgrades_a_cleartext_base_to_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defence in depth: even handed an http:// base, the connector uses TLS.

    The registry is https now, but the OPS documentation still prints http://,
    so anyone wiring this up by hand from the docs would otherwise put a Basic
    auth header and a bearer token on the wire in cleartext.
    """
    monkeypatch.setenv("EPO_OPS_KEY", SENTINEL_KEY)
    monkeypatch.setenv(EPO_OPS_SECRET_ENV, SENTINEL_SECRET)
    rec = epo_handler()
    conn = EpoOpsConnector(clock=FakeClock(), **connector_kwargs(rec))
    # `base` is derived from the source, so simulate a cleartext registry entry
    # the way someone wiring this up from the OPS docs would get it.
    conn.source = dataclasses.replace(conn.source, api_base="http://ops.epo.org/3.2")
    assert conn.source.api_base.startswith("http://")
    try:
        await conn.search('pa="x"', limit=1)
    finally:
        await conn.aclose()

    assert conn.base.startswith("https://")
    assert rec.requests, "no request was made"
    for request in rec.requests:
        assert request.url.scheme == "https"
