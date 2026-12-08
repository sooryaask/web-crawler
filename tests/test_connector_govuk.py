"""Tests for crawler.connectors.govuk (GOV.UK + ONS). OFFLINE, fixture-driven.

Responses come from `tests/fixtures/govuk_*.json`, captured once from the live
APIs. The transport is an `httpx.MockTransport` that raises on any URL a test
did not route, so "no network" is enforced rather than assumed.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

import httpx
import pytest

from crawler.connectors.base import Connector, ConnectorResult, Finding
from crawler.connectors.govuk import (
    GovUkConnector,
    OnsConnector,
    govuk_url,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

pytestmark = pytest.mark.asyncio


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


SEARCH = load("govuk_search.json")
SEARCH_STATS = load("govuk_search_statistics.json")
SEARCH_EMPTY = load("govuk_search_empty.json")
CONTENT = load("govuk_content_vat_rates.json")
CONTENT_404 = load("govuk_content_404.json")

ONS_SEARCH = load("govuk_ons_search.json")
ONS_DATASETS = load("govuk_ons_datasets.json")
ONS_DATASET = load("govuk_ons_dataset.json")
ONS_EDITIONS = load("govuk_ons_editions.json")
ONS_VERSIONS = load("govuk_ons_versions.json")

Handler = Callable[[httpx.Request], httpx.Response]


def routes(**overrides: Any) -> Handler:
    table: dict[str, Any] = {
        "search": httpx.Response(200, json=SEARCH),
        "content": httpx.Response(200, json=CONTENT),
        "ons_search": httpx.Response(200, json=ONS_SEARCH),
        "ons_datasets": httpx.Response(200, json=ONS_DATASETS),
        "ons_dataset": httpx.Response(200, json=ONS_DATASET),
        "ons_editions": httpx.Response(200, json=ONS_EDITIONS),
        "ons_versions": httpx.Response(200, json=ONS_VERSIONS),
    }
    table.update(overrides)

    def which(url: httpx.URL) -> str:
        path = url.path
        if path.endswith("/api/search.json"):
            return "search"
        if "/api/content/" in path:
            return "content"
        if path.endswith("/v1/search"):
            return "ons_search"
        if "/versions" in path:
            return "ons_versions"
        if path.endswith("/editions"):
            return "ons_editions"
        if path.rstrip("/").endswith("/datasets"):
            return "ons_datasets"
        if "/datasets/" in path:
            return "ons_dataset"
        return "unrouted"

    def handler(request: httpx.Request) -> httpx.Response:
        key = which(request.url)
        if key == "unrouted":  # pragma: no cover -- routing bug, not a case
            raise AssertionError(f"test tried to reach an unrouted URL: {request.url}")
        entry = table[key]
        if isinstance(entry, BaseException):
            raise entry
        if callable(entry) and not isinstance(entry, httpx.Response):
            return entry(request)
        return entry

    return handler


def govuk(handler: Handler | None = None, **kw: Any) -> GovUkConnector:
    kw.setdefault("backoff_base", 0.0)
    return GovUkConnector(transport=httpx.MockTransport(handler or routes()), **kw)


def ons(handler: Handler | None = None, **kw: Any) -> OnsConnector:
    kw.setdefault("backoff_base", 0.0)
    return OnsConnector(transport=httpx.MockTransport(handler or routes()), **kw)


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("factory", "key"), [(govuk, "govuk"), (ons, "ons")])
async def test_satisfies_connector_protocol(factory: Any, key: str) -> None:
    c = factory()
    try:
        assert isinstance(c, Connector)
        assert c.source.key == key
        assert c.source.authority.value == "primary_gov"
        assert c.source.authority.is_primary
    finally:
        await c.aclose()


@pytest.mark.parametrize("factory", [govuk, ons])
async def test_identifies_itself_honestly(factory: Any) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("user-agent", ""))
        return routes()(request)

    c = factory(handler)
    try:
        await c.search("inflation")
    finally:
        await c.aclose()
    assert seen and "learning-crawler" in seen[0]
    assert "Mozilla" not in seen[0]


# --------------------------------------------------------------------------
# GOV.UK search parsing
# --------------------------------------------------------------------------


async def test_govuk_search_parses_results() -> None:
    c = govuk()
    try:
        res = await c.search("inflation", limit=10)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 10
    f = res.findings[0]
    expected = SEARCH["results"][0]
    assert f.title == expected["title"]
    assert f.summary == expected["description"]
    assert f.published == expected["public_timestamp"]
    assert f.fields["path"] == expected["link"]
    assert f.fields["document_type"] == expected["content_store_document_type"]
    assert f.fields["match"] == "govuk_search"
    assert f.source_key == "govuk"
    assert "api/search.json" in f.raw_endpoint


async def test_govuk_absolute_url_from_relative_link() -> None:
    """Search returns site-relative paths; an un-absolutised Finding.url is not
    a citation at all."""
    c = govuk()
    try:
        res = await c.search("inflation", limit=5)
    finally:
        await c.aclose()
    for f in res.findings:
        assert f.url.startswith("https://www.gov.uk/")
        assert "//government" not in f.url  # no doubled slash at the join
        assert f.url == "https://www.gov.uk" + f.fields["path"]
    assert res.findings[0].url == "https://www.gov.uk" + SEARCH["results"][0]["link"]


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("/government/statistics/foo", "https://www.gov.uk/government/statistics/foo"),
        ("government/statistics/foo", "https://www.gov.uk/government/statistics/foo"),
        ("/vat-rates", "https://www.gov.uk/vat-rates"),
        # Already absolute (search sometimes points at the assets host) --
        # must pass through untouched, not get a www.gov.uk prefix.
        (
            "https://assets.publishing.service.gov.uk/media/abc/doc.pdf",
            "https://assets.publishing.service.gov.uk/media/abc/doc.pdf",
        ),
        ("http://example.org/x", "http://example.org/x"),
        ("", ""),
        ("   ", ""),
    ],
)
async def test_govuk_url_construction(link: str, expected: str) -> None:
    assert govuk_url(link) == expected


async def test_govuk_search_drops_results_with_no_link() -> None:
    broken = json.loads(json.dumps(SEARCH))
    broken["results"][0].pop("link")
    broken["results"][0].pop("_id", None)
    c = govuk(routes(search=httpx.Response(200, json=broken)))
    try:
        res = await c.search("inflation", limit=50)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == len(broken["results"]) - 1


async def test_govuk_search_respects_limit() -> None:
    c = govuk()
    try:
        res = await c.search("inflation", limit=3)
    finally:
        await c.aclose()
    assert res.count == 3


async def test_govuk_search_empty_query_makes_no_request() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return httpx.Response(200, json=SEARCH)

    c = govuk(handler)
    try:
        res = await c.search("")
    finally:
        await c.aclose()
    assert res.ok is True and res.count == 0
    assert calls == []


# --------------------------------------------------------------------------
# GOV.UK query construction: document_types, order, organisations
# --------------------------------------------------------------------------


async def test_document_types_filter_is_passed_through() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=SEARCH_STATS)

    c = govuk(handler)
    try:
        res = await c.search(
            "inflation",
            limit=5,
            document_types=("national_statistics", "official_statistics"),
        )
    finally:
        await c.aclose()
    assert res.ok, res.reason
    params = seen[0].params
    # Repeated so GOV.UK ORs the values together.
    assert params.get_list("filter_content_store_document_type") == [
        "national_statistics",
        "official_statistics",
    ]
    assert params["q"] == "inflation"
    assert params["count"] == "5"
    assert "link" in params["fields"]
    # ...and the filter actually narrowed what came back.
    types = {f.fields["document_type"] for f in res.findings}
    assert types <= {"national_statistics", "official_statistics"}


async def test_order_is_passed_through_for_recent_first() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=SEARCH_STATS)

    c = govuk(handler)
    try:
        res = await c.search("inflation", order="-public_timestamp", limit=5)
    finally:
        await c.aclose()
    assert seen[0].params["order"] == "-public_timestamp"
    stamps = [f.published for f in res.findings if f.published]
    assert stamps == sorted(stamps, reverse=True), "fixture was captured recent-first"


async def test_no_order_means_no_order_parameter() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=SEARCH)

    c = govuk(handler)
    try:
        await c.search("inflation")
    finally:
        await c.aclose()
    assert "order" not in seen[0].params


async def test_organisations_filter_is_passed_through() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=SEARCH)

    c = govuk(handler)
    try:
        await c.search("inflation", organisations=("hm-treasury",))
    finally:
        await c.aclose()
    assert seen[0].params.get_list("filter_organisations") == ["hm-treasury"]


async def test_govuk_search_zero_results_is_ok_not_an_error() -> None:
    """A filter that matches nothing really does return total 0 (unlike a
    nonsense query, which GOV.UK answers with fuzzy matches)."""
    c = govuk(routes(search=httpx.Response(200, json=SEARCH_EMPTY)))
    try:
        res = await c.search("inflation", document_types=("no_such_document_type_xyzzy",))
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0
    assert "no GOV.UK results" in res.reason


# --------------------------------------------------------------------------
# GOV.UK content API
# --------------------------------------------------------------------------


async def test_govuk_content_returns_one_finding() -> None:
    c = govuk()
    try:
        res = await c.content("vat-rates")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 1
    f = res.findings[0]
    assert f.url == "https://www.gov.uk/vat-rates"
    assert f.title == CONTENT["title"]
    assert f.fields["path"] == "/vat-rates"
    assert f.fields["document_type"] == CONTENT["document_type"]
    assert f.fields["schema_name"] == CONTENT["schema_name"]
    assert f.body, "details.body should have been flattened into Finding.body"
    assert f.raw_endpoint == "https://www.gov.uk/api/content/vat-rates"


@pytest.mark.parametrize(
    "path", ["vat-rates", "/vat-rates", "vat-rates/", "/vat-rates/"]
)
async def test_govuk_content_tolerates_slashes(path: str) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json=CONTENT)

    c = govuk(handler)
    try:
        res = await c.content(path)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert seen[0] == "https://www.gov.uk/api/content/vat-rates"


async def test_govuk_content_empty_path_is_ok_false() -> None:
    c = govuk()
    try:
        res = await c.content("   ")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "no GOV.UK path" in res.reason


async def test_govuk_content_404_is_ok_false() -> None:
    c = govuk(routes(content=httpx.Response(404, text=CONTENT_404["body"])))
    try:
        res = await c.content("no-such-page-xyzzy")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "404" in res.reason
    assert "no-such-page-xyzzy" in res.reason


async def test_govuk_content_flattens_guide_parts() -> None:
    """Guides put the text in details.parts[], not details.body."""
    guide = {
        "base_path": "/a-guide",
        "title": "A guide",
        "document_type": "guide",
        "schema_name": "guide",
        "details": {
            "parts": [
                {"title": "Overview", "body": "<p>one</p>"},
                {"title": "How to apply", "body": "<p>two</p>"},
            ]
        },
    }
    c = govuk(routes(content=httpx.Response(200, json=guide)))
    try:
        res = await c.content("a-guide")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    body = res.findings[0].body
    assert "Overview" in body and "How to apply" in body and "one" in body


async def test_govuk_content_missing_details_is_still_ok() -> None:
    c = govuk(routes(content=httpx.Response(200, json={"base_path": "/x", "title": "X"})))
    try:
        res = await c.content("x")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.findings[0].body == ""
    assert res.findings[0].url == "https://www.gov.uk/x"


# --------------------------------------------------------------------------
# ONS -- beta API (verified live during this build)
# --------------------------------------------------------------------------


async def test_ons_search_parses_items_and_absolutises_uris() -> None:
    c = ons()
    try:
        res = await c.search("consumer price inflation", limit=10)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 10
    f = res.findings[0]
    item = ONS_SEARCH["items"][0]
    assert f.title == item["title"]
    assert f.url == "https://www.ons.gov.uk" + item["uri"]
    assert f.url.startswith("https://www.ons.gov.uk/")
    assert f.published == item["release_date"]
    assert f.fields["content_type"] == item["type"]
    assert f.fields["match"] == "ons_search"
    assert f.source_key == "ons"
    assert "api.beta.ons.gov.uk" in f.raw_endpoint


async def test_ons_search_content_type_filter_is_passed_through() -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, json=ONS_SEARCH)

    c = ons(handler)
    try:
        await c.search("inflation", limit=4, content_types=("bulletin", "dataset_landing_page"))
    finally:
        await c.aclose()
    assert seen[0].params.get_list("content_type") == ["bulletin", "dataset_landing_page"]
    assert seen[0].params["limit"] == "4"


async def test_ons_search_empty_items_is_ok() -> None:
    c = ons(routes(ons_search=httpx.Response(200, json={"count": 0, "items": []})))
    try:
        res = await c.search("zzqqxx")
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0
    assert "no ONS results" in res.reason


async def test_ons_datasets_catalogue() -> None:
    c = ons()
    try:
        res = await c.datasets(limit=10)
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == len(ONS_DATASETS["items"])
    f = res.findings[0]
    item = ONS_DATASETS["items"][0]
    assert f.title == item["title"]
    assert f.url == f"https://www.ons.gov.uk/datasets/{item['id']}"
    assert f.fields["dataset_id"] == item["id"]
    assert f.fields["match"] == "ons_datasets"


async def test_ons_single_dataset() -> None:
    c = ons()
    try:
        res = await c.dataset("wellbeing-quarterly")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == 1
    f = res.findings[0]
    assert f.url == "https://www.ons.gov.uk/datasets/wellbeing-quarterly"
    assert f.fields["release_frequency"] == ONS_DATASET["release_frequency"]
    assert f.fields["latest_version_api"].startswith("https://api.beta.ons.gov.uk/v1/")


async def test_ons_editions() -> None:
    c = ons()
    try:
        res = await c.editions("wellbeing-quarterly")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == len(ONS_EDITIONS["items"])
    f = res.findings[0]
    assert f.fields["edition"] == "time-series"
    assert f.fields["latest_version"]
    assert f.url == (
        "https://www.ons.gov.uk/datasets/wellbeing-quarterly/editions/time-series"
        f"/versions/{f.fields['latest_version']}"
    )


async def test_ons_versions() -> None:
    c = ons()
    try:
        res = await c.versions("wellbeing-quarterly", "time-series")
    finally:
        await c.aclose()
    assert res.ok, res.reason
    assert res.count == len(ONS_VERSIONS["items"])
    f = res.findings[0]
    assert f.fields["dataset_id"] == "wellbeing-quarterly"
    assert f.fields["edition"] == "time-series"
    assert f.fields["version"]
    assert f.url.startswith(
        "https://www.ons.gov.uk/datasets/wellbeing-quarterly/editions/time-series/versions/"
    )
    assert isinstance(f.fields["downloads"], dict)
    assert isinstance(f.fields["dimensions"], list)


async def test_ons_versions_needs_both_arguments() -> None:
    c = ons()
    try:
        res = await c.versions("wellbeing-quarterly", "")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "edition" in res.reason


async def test_ons_dataset_404_is_ok_false() -> None:
    c = ons(routes(ons_dataset=httpx.Response(404, text="dataset not found")))
    try:
        res = await c.dataset("not-a-real-dataset-xyz")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "404" in res.reason


async def test_ons_base_url_is_the_beta_api() -> None:
    c = ons()
    try:
        assert c._base == "https://api.beta.ons.gov.uk/v1"
    finally:
        await c.aclose()


async def test_ons_base_url_is_overridable() -> None:
    """So the retired api.ons.gov.uk host, or a future move, is a one-liner."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json=ONS_SEARCH)

    c = OnsConnector(
        base_url="https://example.invalid/v2",
        transport=httpx.MockTransport(handler),
    )
    try:
        await c.search("inflation")
    finally:
        await c.aclose()
    assert seen[0].startswith("https://example.invalid/v2/search")


# --------------------------------------------------------------------------
# Failure modes -- none of these may raise, on either connector
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        '{"results": [{"title": "half a',   # truncated
        "<html>502 Bad Gateway</html>",      # HTML instead of JSON
        "",                                  # empty body
    ],
)
async def test_govuk_malformed_json_is_ok_false(body: str) -> None:
    c = govuk(routes(search=httpx.Response(200, text=body,
                                           headers={"content-type": "application/json"})))
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert isinstance(res, ConnectorResult)
    assert res.ok is False
    assert "malformed JSON" in res.reason


async def test_govuk_content_malformed_json_is_ok_false() -> None:
    c = govuk(routes(content=httpx.Response(200, text='{"title": ',
                                            headers={"content-type": "application/json"})))
    try:
        res = await c.content("vat-rates")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "malformed JSON" in res.reason


async def test_govuk_content_wrong_payload_type_is_ok_false() -> None:
    c = govuk(routes(content=httpx.Response(200, json=["not", "an", "object"])))
    try:
        res = await c.content("vat-rates")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "unexpected payload type" in res.reason


async def test_ons_malformed_json_is_ok_false() -> None:
    c = ons(routes(ons_search=httpx.Response(200, text='{"items": [',
                                             headers={"content-type": "application/json"})))
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "malformed JSON" in res.reason


async def test_govuk_search_non_dict_payload_is_ok_with_zero_findings() -> None:
    """Valid JSON of the wrong shape must not crash the parse."""
    c = govuk(routes(search=httpx.Response(200, json=[1, 2, 3])))
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert res.ok is True
    assert res.count == 0


@pytest.mark.parametrize("factory", [govuk, ons])
async def test_timeout_is_ok_false(factory: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    c = factory(handler)
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert isinstance(res, ConnectorResult)
    assert res.ok is False
    assert "timeout" in res.reason.lower()


@pytest.mark.parametrize("factory", [govuk, ons])
async def test_connect_error_is_ok_false(factory: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("name resolution failed")

    c = factory(handler)
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert res.ok is False
    assert "transport error" in res.reason


async def test_429_is_retried_twice_then_reported() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(429, text="slow down")

    c = govuk(handler, max_retries=2)
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert len(attempts) == 3
    assert res.ok is False
    assert "429" in res.reason


async def test_503_then_success_recovers() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=ONS_SEARCH)

    c = ons(handler, max_retries=2)
    try:
        res = await c.search("inflation", limit=2)
    finally:
        await c.aclose()
    assert res.ok is True, res.reason
    assert res.count == 2
    assert calls["n"] == 2


async def test_timeout_after_retries_counts_every_attempt() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ReadTimeout("slow")

    c = govuk(handler, max_retries=2)
    try:
        res = await c.search("inflation")
    finally:
        await c.aclose()
    assert len(attempts) == 3
    assert res.ok is False
    assert res.requests_made == 3


async def test_findings_are_findings_with_provenance() -> None:
    c = govuk()
    try:
        res = await c.search("inflation", limit=2)
    finally:
        await c.aclose()
    for f in res.findings:
        assert isinstance(f, Finding)
        assert f.url.startswith("https://")
        assert f.raw_endpoint.startswith("https://")
        assert f.retrieved_at.tzinfo is not None
        assert f.is_primary
