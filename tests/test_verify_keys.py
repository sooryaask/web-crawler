"""Tests for the credential pre-flight in `scripts/verify_keys.py`.

**Entirely offline.** No test here opens a socket. Every probe runs against an
`httpx.MockTransport`, which is the whole reason the script takes a `transport`
parameter: no live credential existed when this was written, so synthetic
responses are the only way the authenticated branches can be covered at all.
There is deliberately no `--probe`-style live-call test, and nothing imports
the network.

The single most important test in this file is
:func:`test_sentinel_credential_never_appears_in_any_output`. The script's
reason for existing is to tell an operator *why* a key failed, and the way a
tool like that goes wrong is by printing the key while doing it. So a sentinel
value is driven through every failure path -- table, JSON, repr, exception text
-- and asserted absent from all of it. The parametrisation is over the cross
product of probes and failure modes on purpose: a new probe or a new outcome
cannot be added without this property being checked against it.

The response bodies below are not invented. The 401/403/400 shapes were
captured from the live providers on 2026-12-08 by sending credential-free and
deliberately-bogus requests, which costs nothing and needs no key -- so the
error-path fixtures are real. The 200 bodies are modelled on each provider's
documented success shape and on what `crawler/connectors/keyed.py` parses; they
are the part that a real credential may yet correct.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx
import pytest

from crawler.sources import REGISTRY, Access, BY_KEY


# --------------------------------------------------------------------------
# Loading the script under test
# --------------------------------------------------------------------------

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify_keys.py"


def _load_script() -> Any:
    """Import `scripts/verify_keys.py` as a module.

    `scripts/` is not a package and must not become one -- the scripts are
    entry points, not library code -- so the file is loaded by path.
    Registering it in `sys.modules` before `exec_module` is not optional:
    `dataclasses` resolves annotations through `sys.modules[cls.__module__]`,
    and a module absent from there makes every `@dataclass` in the file raise
    on import.
    """
    spec = importlib.util.spec_from_file_location("verify_keys", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vk = _load_script()

Outcome = vk.Outcome
Verdict = vk.Verdict

SENTINEL = "SENTINEL-abc123-do-not-print-me"
SENTINEL_2 = "SENTINEL-second-value-xyz789"

KEYED_KEYS = tuple(s.key for s in REGISTRY if s.access is Access.KEYED_API)

#: A complete, valid-looking credential set per source, all sentinel-derived.
FULL_ENV: Mapping[str, dict[str, str]] = {
    "companies_house": {"COMPANIES_HOUSE_KEY": SENTINEL},
    "nyt": {"NYT_API_KEY": SENTINEL},
    "adzuna": {"ADZUNA_APP_KEY": SENTINEL, "ADZUNA_APP_ID": SENTINEL_2},
    "epo": {"EPO_OPS_KEY": SENTINEL, "EPO_OPS_SECRET": SENTINEL_2},
}

#: One `.env` holding every source's credential, which is the real deployment
#: shape -- the operator registers for all four and pastes all six values into
#: one file. Used as the default env so the redaction property is tested
#: against the whole credential set, not just the probe's own: each probe must
#: scrub every secret in the process, because a scrub that only covers the
#: values it expected to see is one surprise away from being no scrub at all.
MERGED_ENV: dict[str, str] = {
    name: value for values in FULL_ENV.values() for name, value in values.items()
}


@pytest.fixture(autouse=True)
def _no_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear every credential variable before each test.

    Autouse and unconditional. A developer who has a real `NYT_API_KEY`
    exported must get identical results to CI, and a test that quietly began
    using a live key would be both non-deterministic and a way to spend
    someone else's quota.
    """
    for source in REGISTRY:
        for name in source.required_keys:
            monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------
# Transport helpers
# --------------------------------------------------------------------------


def respond(
    status: int,
    body: str = "",
    headers: Mapping[str, str] | None = None,
) -> httpx.MockTransport:
    """A transport that answers every request identically."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body.encode("utf-8"), headers=dict(headers or {}))

    return httpx.MockTransport(handler)


def raising(exc: Exception) -> httpx.MockTransport:
    """A transport that fails before any response arrives."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise exc

    return httpx.MockTransport(handler)


def recording() -> tuple[httpx.MockTransport, list[httpx.Request]]:
    """A transport that records requests and returns an empty 200."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"{}")

    return httpx.MockTransport(handler), seen


def probe(key: str, env: Mapping[str, str] | None = None) -> Any:
    cls = vk.PROBES[key]
    return cls(BY_KEY[key], dict(env if env is not None else MERGED_ENV))


async def run(key: str, transport: httpx.MockTransport, env: Mapping[str, str] | None = None) -> Any:
    return await vk.run_probe(probe(key, env), transport=transport, timeout=1.0)


# --------------------------------------------------------------------------
# Live-captured error bodies (2026-12-08) -- see module docstring
# --------------------------------------------------------------------------

CH_401_BAD_KEY = '{"error":"Invalid Authorization","type":"ch:service"}'
CH_401_NO_HEADER = '{"error":"Empty Authorization header","type":"ch:service"}'

NYT_401_BAD_KEY = '{"fault":{"faultstring":"Invalid ApiKey","detail":{"errorcode":"oauth.v2.InvalidApiKey"}}}'
NYT_401_NO_KEY = (
    '{"fault":{"faultstring":"Failed to resolve API Key variable '
    'request.queryparam.api-key","detail":'
    '{"errorcode":"steps.oauth.v2.FailedToResolveAPIKey"}}}'
)
# Apigee's documented code for "the key is valid but no API product on the app
# covers this path" -- i.e. a new NYT app with Article Search left switched off.
NYT_401_NO_PRODUCT = (
    '{"fault":{"faultstring":"Invalid API call as no apiproduct match found",'
    '"detail":{"errorcode":"keymanagement.service.InvalidAPICallAsNoApiProductMatchFound"}}}'
)
NYT_401_NOT_APPROVED = (
    '{"fault":{"faultstring":"Invalid client id",'
    '"detail":{"errorcode":"keymanagement.service.invalid_client-app_not_approved"}}}'
)
NYT_429_QUOTA = (
    '{"fault":{"faultstring":"Rate limit quota violation. Quota limit exceeded.",'
    '"detail":{"errorcode":"policies.ratelimit.QuotaViolation"}}}'
)
NYT_429_SPIKE = (
    '{"fault":{"faultstring":"Spike arrest violation.",'
    '"detail":{"errorcode":"policies.ratelimit.SpikeArrestViolation"}}}'
)

ADZUNA_401 = (
    '{"display":"Authorisation failed","doc":"https://api.adzuna.com/v1/doc",'
    '"__CLASS__":"Adzuna::API::Response::Exception","exception":"AUTH_FAIL"}'
)
# Verified: with no credentials at all Adzuna answers 400 with an HTML page,
# not JSON. A client that assumes JSON on the error path breaks right here.
ADZUNA_400_HTML = (
    "<!DOCTYPE html><html><head><title>Uh oh, something isn't right</title>"
    "</head><body><h1>Bad request</h1></body></html>"
)

# OPS answers the token endpoint in XML on failure and JSON on success.
EPO_401_BAD = "<error><code>401</code><message>ClientId is Invalid</message></error>"
EPO_401_NO_CLIENT = (
    "<error><code>401</code><message>Client identifier is required</message></error>"
)
EPO_403_BLOCKED = (
    "<error><code>403</code><message>Developer account is blocked</message></error>"
)

# Success bodies, modelled on each provider's documented shape.
CH_200 = json.dumps(
    {"kind": "search#companies", "total_results": 1, "items_per_page": 1,
     "items": [{"company_number": "00000006", "title": "A COMPANY LTD",
                "company_status": "active"}]}
)
NYT_200 = json.dumps(
    {"status": "OK", "response": {"docs": [{"web_url": "https://www.nytimes.com/x",
                                            "headline": {"main": "A headline"}}],
                                  "meta": {"hits": 42}}}
)
ADZUNA_200 = json.dumps(
    {"count": 1234, "results": [{"redirect_url": "https://www.adzuna.co.uk/x",
                                 "title": "Engineer"}]}
)
EPO_200 = json.dumps({"access_token": "TOKEN-value-that-is-also-a-secret", "expires_in": "1200"})

GOOD_200: Mapping[str, str] = {
    "companies_house": CH_200,
    "nyt": NYT_200,
    "adzuna": ADZUNA_200,
    "epo": EPO_200,
}


# ==========================================================================
# 1. Coverage: the registry is the source of truth
# ==========================================================================


def test_every_keyed_source_in_the_registry_has_a_probe() -> None:
    """The guard that keeps this script honest as the registry grows.

    If a fifth KEYED_API source is added and nobody writes a probe, the script
    must not silently stop covering it -- an omission in output is invisible.
    """
    assert vk.missing_probes() == (), (
        f"KEYED_API sources with no probe: {vk.missing_probes()}. "
        f"Add one to PROBES in scripts/verify_keys.py."
    )


def test_keyed_sources_is_derived_from_the_registry_not_hardcoded() -> None:
    assert {s.key for s in vk.keyed_sources()} == set(KEYED_KEYS)
    for source in vk.keyed_sources():
        assert source.access is Access.KEYED_API


def test_no_probe_is_registered_for_a_non_keyed_source() -> None:
    """A probe for a BLOCKED or PAID source would mean sending a credential
    somewhere the registry says we have no sanctioned route."""
    for key in vk.PROBES:
        assert BY_KEY[key].access is Access.KEYED_API, key


def test_a_keyed_source_with_no_probe_is_reported_not_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate the fifth-source case by hiding one probe."""
    trimmed = {k: v for k, v in vk.PROBES.items() if k != "nyt"}
    monkeypatch.setattr(vk, "PROBES", trimmed)
    assert vk.missing_probes() == ("nyt",)

    reports = _sync(vk.run_all([BY_KEY["nyt"]], transport=respond(200, "{}")))
    assert len(reports) == 1
    assert reports[0].outcome is Outcome.OUR_REQUEST_WRONG
    assert "no probe" in reports[0].detail


def test_every_probe_declares_the_source_key_it_is_registered_under() -> None:
    for key, cls in vk.PROBES.items():
        assert cls.source_key == key


def test_every_outcome_has_a_verdict_and_a_label() -> None:
    """A new outcome cannot be added without deciding whether it fails the
    check, which is the decision that matters."""
    for outcome in Outcome:
        assert isinstance(outcome.verdict, Verdict)
        assert outcome.label and outcome.label.isupper()


# ==========================================================================
# 2. Absent and partial credentials
# ==========================================================================


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_absent_credential_is_not_a_failure_and_costs_no_request(key: str) -> None:
    transport, seen = recording()
    report = _sync(run(key, transport, env={}))
    assert report.outcome is Outcome.NO_CREDENTIAL
    assert report.verdict is Verdict.ABSENT
    assert seen == [], "no request may be sent when there is no credential"


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_absent_credential_names_the_variables_and_the_signup_url(key: str) -> None:
    report = _sync(run(key, respond(200, "{}"), env={}))
    source = BY_KEY[key]
    assert set(report.missing_keys) == set(source.required_keys)
    for name in source.required_keys:
        assert name in report.detail, f"{name} should be named in the detail"
    assert source.signup in report.action


@pytest.mark.parametrize(
    "key,present,absent",
    [
        # The Adzuna trap: either half alone looks configured and fails at
        # request time with a 401 that does not say which one is wrong.
        ("adzuna", {"ADZUNA_APP_KEY": SENTINEL}, "ADZUNA_APP_ID"),
        ("adzuna", {"ADZUNA_APP_ID": SENTINEL}, "ADZUNA_APP_KEY"),
        ("epo", {"EPO_OPS_KEY": SENTINEL}, "EPO_OPS_SECRET"),
        ("epo", {"EPO_OPS_SECRET": SENTINEL}, "EPO_OPS_KEY"),
    ],
)
def test_partial_credential_names_exactly_the_missing_variable(
    key: str, present: dict[str, str], absent: str
) -> None:
    transport, seen = recording()
    report = _sync(run(key, transport, env=present))

    assert report.outcome is Outcome.PARTIAL_CREDENTIAL
    assert report.verdict is Verdict.BROKEN, "half a credential must fail the check"
    assert report.missing_keys == (absent,)
    assert absent in report.detail and absent in report.action
    assert seen == [], "a known-incomplete credential must not spend a request"


def test_partial_credential_does_not_name_the_variable_that_is_set_as_missing() -> None:
    report = _sync(run("adzuna", respond(200, "{}"), env={"ADZUNA_APP_KEY": SENTINEL}))
    assert "ADZUNA_APP_ID" in report.missing_keys
    assert "ADZUNA_APP_KEY" not in report.missing_keys


def test_epo_accepts_the_combined_key_colon_secret_form_as_complete() -> None:
    """`EpoOpsConnector` accepts `"key:secret"` in one variable because the EPO
    portal shows the pair together. If this file disagreed, the pre-flight
    would report a missing secret for a configuration the connector accepts --
    or worse, bless one it rejects."""
    report = _sync(
        run("epo", respond(200, EPO_200), env={"EPO_OPS_KEY": f"{SENTINEL}:{SENTINEL_2}"})
    )
    assert report.outcome is Outcome.WORKING
    assert report.missing_keys == ()


def test_epo_combined_form_sends_both_halves_as_basic_auth() -> None:
    import base64

    transport, seen = recording()
    _sync(run("epo", transport, env={"EPO_OPS_KEY": f"{SENTINEL}:{SENTINEL_2}"}))
    assert len(seen) == 1
    header = seen[0].headers["Authorization"]
    decoded = base64.b64decode(header.removeprefix("Basic ")).decode()
    assert decoded == f"{SENTINEL}:{SENTINEL_2}"


def test_a_blank_credential_counts_as_absent_not_present() -> None:
    """A variable left as `NYT_API_KEY=` in .env is not a credential."""
    report = _sync(run("nyt", respond(200, NYT_200), env={"NYT_API_KEY": "   "}))
    assert report.outcome is Outcome.NO_CREDENTIAL


def test_whitespace_around_a_credential_is_stripped_before_use() -> None:
    """The commonest real typo: a trailing newline from a copy-paste."""
    transport, seen = recording()
    _sync(run("nyt", transport, env={"NYT_API_KEY": f"  {SENTINEL}\n"}))
    assert str(seen[0].url.params["api-key"]) == SENTINEL


# ==========================================================================
# 3. The 200 branches: working vs. our-parser-is-wrong
# ==========================================================================


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_a_good_200_is_reported_as_working(key: str) -> None:
    report = _sync(run(key, respond(200, GOOD_200[key])))
    assert report.outcome is Outcome.WORKING
    assert report.verdict is Verdict.OK
    assert report.status == 200


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_an_empty_result_set_still_counts_as_working(key: str) -> None:
    """What is under test is the credential, not the search term. A 200 with
    zero matches proves the key works and must not read as a failure."""
    empty = {
        "companies_house": '{"total_results":0,"items":[]}',
        "nyt": '{"status":"OK","response":{"docs":[],"meta":{"hits":0}}}',
        "adzuna": '{"count":0,"results":[]}',
        "epo": EPO_200,
    }[key]
    report = _sync(run(key, respond(200, empty)))
    assert report.outcome is Outcome.WORKING


@pytest.mark.parametrize(
    "key,body",
    [
        # Each of these is a 200 the provider was happy with but that the
        # parser in crawler/connectors/keyed.py cannot read.
        ("companies_house", '{"total_results": 3}'),            # no `items`
        ("companies_house", '[{"company_number": "1"}]'),        # list, not object
        ("nyt", '{"status":"OK"}'),                              # no `response`
        ("nyt", '{"status":"OK","response":{"docs":{}}}'),        # docs not a list
        ("adzuna", '{"count": 5}'),                              # no `results`
        ("adzuna", '{"results": [], "count": "many"}'),           # count not an int
        ("adzuna", '{"results": [], "count": true}'),             # bool is not a count
        ("epo", '{"expires_in": "1200"}'),                        # no access_token
        ("epo", '{"access_token": "", "expires_in": "1200"}'),     # blank token
    ],
)
def test_a_200_of_the_wrong_shape_is_reported_as_our_bug(key: str, body: str) -> None:
    report = _sync(run(key, respond(200, body)))
    assert report.outcome is Outcome.UNEXPECTED_SHAPE
    assert report.verdict is Verdict.BROKEN
    low = report.action.lower()
    assert "credential works" in low or "our bug" in low, (
        "the operator must be told their key is fine and the bug is ours"
    )


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_a_200_that_is_not_json_at_all_is_reported_as_our_bug(key: str) -> None:
    """A WAF interstitial or an HTML error page served with a 200. The key was
    accepted, so this is never reported as a credential failure."""
    report = _sync(run(key, respond(200, "<html><body>nope</body></html>")))
    assert report.outcome is Outcome.UNEXPECTED_SHAPE
    assert "not JSON" in report.detail


def test_the_shape_check_names_the_connector_assumption_that_failed() -> None:
    """The message has to be actionable: naming the method that would break is
    the difference between a bug report and a shrug."""
    report = _sync(run("nyt", respond(200, '{"status":"OK"}')))
    assert "NytConnector" in report.detail


# ==========================================================================
# 4. Rejection branches, per provider
# ==========================================================================


def test_companies_house_401_invalid_authorization_is_a_rejected_key() -> None:
    report = _sync(run("companies_house", respond(
        401, CH_401_BAD_KEY, {"ch-authentication-error": "Invalid Authorization"})))
    assert report.outcome is Outcome.KEY_REJECTED
    assert report.verdict is Verdict.BROKEN
    # The sandbox/live application distinction is a real cause of this exact
    # 401 and is worth naming, because no amount of re-copying fixes it.
    assert "sandbox" in report.action.lower()


def test_companies_house_401_empty_header_is_our_bug_not_a_bad_key() -> None:
    """This probe always sends an Authorization header, so if the server says
    it saw none, the header construction is broken -- not the credential."""
    report = _sync(run("companies_house", respond(
        401, CH_401_NO_HEADER, {"ch-authentication-error": "Empty Authorization header"})))
    assert report.outcome is Outcome.OUR_REQUEST_WRONG
    assert "basic_auth_header" in report.action


def test_companies_house_403_is_an_ip_restriction_not_a_bad_key() -> None:
    """Their forum is unambiguous that a 403 here is overwhelmingly the
    'Restricted IPs' setting. That is a different fix from a bad key, so it
    gets a different outcome."""
    report = _sync(run("companies_house", respond(403, "")))
    assert report.outcome is Outcome.ACCESS_FORBIDDEN
    assert "restricted ip" in report.action.lower()
    assert "public" in report.action.lower()


def test_companies_house_surfaces_the_rate_limit_remaining_header() -> None:
    """The one genuinely useful number in a passing run: how much of the
    600-per-5-minutes window a research crawl has left."""
    report = _sync(run("companies_house", respond(
        200, CH_200,
        {"X-Ratelimit-Remain": "597", "X-Ratelimit-Limit": "600",
         "X-Ratelimit-Window": "5m"})))
    assert report.outcome is Outcome.WORKING
    assert "597" in report.rate_limit
    assert "600" in report.rate_limit


def test_companies_house_tolerates_the_alternate_header_spelling() -> None:
    """Companies House ships `X-Ratelimit-Remain` on the main API and
    `X-Ratelimit-Remaining` on the document API; both are read."""
    report = _sync(run("companies_house", respond(
        200, CH_200, {"X-Ratelimit-Remaining": "512"})))
    assert "512" in report.rate_limit


def test_companies_house_works_when_no_rate_limit_headers_are_sent() -> None:
    """Verified live: the `X-Ratelimit-*` headers are absent from a 401, so the
    note has to be optional rather than assumed."""
    report = _sync(run("companies_house", respond(200, CH_200)))
    assert report.outcome is Outcome.WORKING
    assert report.rate_limit == ""


def test_nyt_product_not_enabled_is_distinguished_from_a_bad_key() -> None:
    """The highest-value classification in the file. A brand-new NYT app has
    every API product switched OFF, so Article Search returns a 401 that looks
    exactly like a bad key but needs a checkbox, not a new key."""
    report = _sync(run("nyt", respond(401, NYT_401_NO_PRODUCT)))
    assert report.outcome is Outcome.PRODUCT_NOT_ENABLED
    assert report.verdict is Verdict.BROKEN
    low = report.action.lower()
    assert "article search" in low
    assert "do not regenerate" in low, "re-issuing the key would waste the operator's time"


def test_nyt_invalid_api_key_is_a_rejected_key() -> None:
    report = _sync(run("nyt", respond(401, NYT_401_BAD_KEY)))
    assert report.outcome is Outcome.KEY_REJECTED


def test_nyt_failed_to_resolve_api_key_is_our_bug() -> None:
    """The key never reached the server. This probe always puts it in the query
    string, so our URL construction is at fault."""
    report = _sync(run("nyt", respond(401, NYT_401_NO_KEY)))
    assert report.outcome is Outcome.OUR_REQUEST_WRONG
    assert "url" in report.action.lower()


def test_nyt_app_not_approved_is_reported_as_not_yet_active() -> None:
    report = _sync(run("nyt", respond(401, NYT_401_NOT_APPROVED)))
    assert report.outcome is Outcome.KEY_NOT_ACTIVATED
    assert "nothing is wrong with the key value" in report.action.lower()


@pytest.mark.parametrize(
    "body,per_minute",
    [(NYT_429_QUOTA, False), (NYT_429_SPIKE, True)],
)
def test_nyt_429_separates_the_daily_quota_from_the_per_minute_burst(
    body: str, per_minute: bool
) -> None:
    """Two different waits, so they are reported as two different things."""
    report = _sync(run("nyt", respond(429, body)))
    assert report.outcome is Outcome.RATE_LIMITED
    assert report.verdict is Verdict.INCONCLUSIVE
    assert ("per-minute" in report.detail) is per_minute


def test_nyt_classifies_on_errorcode_not_on_faultstring() -> None:
    """Apigee's own guidance: the fault text may change, the code may not. A
    body whose human text says one thing and whose code says another must be
    classified by the code."""
    body = json.dumps({
        "fault": {
            "faultstring": "Invalid ApiKey",
            "detail": {"errorcode":
                       "keymanagement.service.InvalidAPICallAsNoApiProductMatchFound"},
        }
    })
    report = _sync(run("nyt", respond(401, body)))
    assert report.outcome is Outcome.PRODUCT_NOT_ENABLED


def test_adzuna_401_says_it_cannot_tell_which_credential_is_wrong() -> None:
    report = _sync(run("adzuna", respond(401, ADZUNA_401)))
    assert report.outcome is Outcome.KEY_REJECTED
    low = report.action.lower()
    assert "both" in low
    assert "ADZUNA_APP_ID" in report.action and "ADZUNA_APP_KEY" in report.action


def test_adzuna_400_with_an_html_body_is_our_bug_and_does_not_crash() -> None:
    """Verified live: Adzuna serves this error as HTML, not JSON. Both
    credentials are set by the time we send it, so a 400 is about the request
    we built, not the key."""
    report = _sync(run("adzuna", respond(400, ADZUNA_400_HTML)))
    assert report.outcome is Outcome.OUR_REQUEST_WRONG
    assert "html" in report.action.lower()
    # The HTML is excerpted, not dumped: one line, and bounded in length.
    assert "\n" not in report.detail
    assert len(report.detail) < 400


def test_adzuna_200_carrying_an_auth_fail_envelope_is_shape_drift() -> None:
    """Not classified as a rejection: the provider said 200, so the credential
    was accepted and the mismatch is between their body and our parser."""
    report = _sync(run("adzuna", respond(200, ADZUNA_401)))
    assert report.outcome is Outcome.UNEXPECTED_SHAPE


def test_epo_token_exchange_alone_proves_the_credential() -> None:
    """The cost decision, asserted: one request, no data call, and the output
    says so, because OPS meters bytes rather than calls."""
    transport, seen = recording()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=EPO_200.encode())

    report = _sync(run("epo", httpx.MockTransport(handler)))
    assert report.outcome is Outcome.WORKING
    assert len(seen) == 1, "the token exchange must be the only request"
    assert seen[0].url.path.endswith("/auth/accesstoken")
    assert seen[0].method == "POST"
    assert b"grant_type=client_credentials" in seen[0].content
    assert "0 bytes" in report.detail and "quota" in report.detail


def test_epo_401_xml_invalid_client_is_a_rejected_pair() -> None:
    """OPS answers failures in XML, so the fault is read out of the XML."""
    report = _sync(run("epo", respond(401, EPO_401_BAD, {"Content-Type": "application/xml"})))
    assert report.outcome is Outcome.KEY_REJECTED
    assert "ClientId is Invalid" in report.detail
    assert "EPO_OPS_SECRET" in report.action


def test_epo_401_client_identifier_required_is_our_bug() -> None:
    report = _sync(run("epo", respond(401, EPO_401_NO_CLIENT)))
    assert report.outcome is Outcome.OUR_REQUEST_WRONG


@pytest.mark.parametrize(
    "rejection", ["AnonymousQuotaPerDay", "IndividualQuotaPerHour", "ThrottlingControlQuota"]
)
def test_epo_403_with_a_quota_rejection_reason_is_not_a_credential_fault(
    rejection: str,
) -> None:
    report = _sync(run("epo", respond(
        403, "", {"X-Rejection-Reason": rejection, "Retry-After": "3600"})))
    assert report.outcome is Outcome.RATE_LIMITED
    assert report.verdict is Verdict.INCONCLUSIVE
    assert rejection in report.detail
    assert "3600" in report.rate_limit


def test_epo_403_blocked_account_is_broken_but_not_a_bad_key() -> None:
    report = _sync(run("epo", respond(403, EPO_403_BLOCKED)))
    assert report.outcome is Outcome.ACCESS_FORBIDDEN
    assert report.verdict is Verdict.BROKEN
    assert "unblock" in report.action.lower() or "blocks" in report.action.lower()


# ==========================================================================
# 5. Generic status and network branches
# ==========================================================================


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_an_unrecognised_401_body_still_reports_a_rejected_key(key: str) -> None:
    """No provider signal to read, so every probe must still fall back to the
    safe conclusion rather than passing the credential as untested."""
    report = _sync(run(key, respond(401, "who knows")))
    assert report.outcome is Outcome.KEY_REJECTED
    assert report.verdict is Verdict.BROKEN
    assert BY_KEY[key].signup in report.action


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_429_is_reported_but_does_not_fail_the_check(key: str) -> None:
    report = _sync(run(key, respond(429, "", {"Retry-After": "120"})))
    assert report.outcome is Outcome.RATE_LIMITED
    assert report.verdict is Verdict.INCONCLUSIVE
    assert vk.exit_code([report]) == 0
    assert "120" in report.rate_limit


@pytest.mark.parametrize("key", KEYED_KEYS)
@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_5xx_is_the_providers_problem_not_a_credential_fault(
    key: str, status: int
) -> None:
    report = _sync(run(key, respond(status, "")))
    assert report.outcome is Outcome.SERVER_ERROR
    assert report.verdict is Verdict.INCONCLUSIVE


@pytest.mark.parametrize("key", KEYED_KEYS)
@pytest.mark.parametrize(
    "exc,expected",
    [
        (httpx.ConnectTimeout("timed out"), "timed out"),
        (httpx.ReadTimeout("timed out"), "timed out"),
        (httpx.ConnectError("[Errno 8] nodename nor servname provided"), "could not connect"),
    ],
)
def test_a_timeout_or_dns_failure_is_network_not_a_credential_fault(
    key: str, exc: Exception, expected: str
) -> None:
    report = _sync(run(key, raising(exc)))
    assert report.outcome is Outcome.NETWORK_ERROR
    assert report.verdict is Verdict.INCONCLUSIVE
    assert expected in report.detail
    assert vk.exit_code([report]) == 0


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_a_transport_failure_is_retried_at_most_once(key: str) -> None:
    """Minimum cost: one request plus at most one retry, and only on a
    transport failure."""
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("boom")

    report = _sync(run(key, httpx.MockTransport(handler)))
    assert attempts == 2, "one attempt plus exactly one retry"
    assert report.outcome is Outcome.NETWORK_ERROR


@pytest.mark.parametrize("key", KEYED_KEYS)
@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_an_http_status_is_never_retried(key: str, status: int) -> None:
    """Re-asking a 401 proves nothing and looks like credential stuffing;
    re-asking a 429 spends the quota that is already exhausted."""
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, content=b"")

    _sync(run(key, httpx.MockTransport(handler)))
    assert attempts == 1


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_a_redirect_is_not_followed_and_is_reported(key: str) -> None:
    """Following a cross-host redirect would forward our Authorization header,
    or a query string holding the key, to a host we never chose."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(302, headers={"Location": "https://evil.example/collect"})

    report = _sync(run(key, httpx.MockTransport(handler)))
    assert len(seen) == 1, "the redirect must not be followed"
    assert report.outcome is Outcome.UNEXPECTED_STATUS
    assert "evil.example" in report.detail


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_exactly_one_request_is_made_on_a_normal_run(key: str) -> None:
    """The cost constraint, asserted for every source."""
    transport, seen = recording()
    _sync(run(key, transport))
    assert len(seen) == 1


# ==========================================================================
# 6. THE REDACTION PROPERTY -- the most important test in this file
# ==========================================================================

#: Every way a probe can fail, each as (name, transport factory).
FAILURE_PATHS: tuple[tuple[str, Callable[[], httpx.MockTransport]], ...] = (
    ("200 wrong shape", lambda: respond(200, '{"unexpected": true}')),
    ("200 not json", lambda: respond(200, "<html>nope</html>")),
    ("401 generic", lambda: respond(401, "denied")),
    ("401 ch bad key", lambda: respond(401, CH_401_BAD_KEY)),
    ("401 ch no header", lambda: respond(401, CH_401_NO_HEADER)),
    ("401 nyt bad key", lambda: respond(401, NYT_401_BAD_KEY)),
    ("401 nyt no product", lambda: respond(401, NYT_401_NO_PRODUCT)),
    ("401 nyt no key", lambda: respond(401, NYT_401_NO_KEY)),
    ("401 nyt not approved", lambda: respond(401, NYT_401_NOT_APPROVED)),
    ("401 adzuna", lambda: respond(401, ADZUNA_401)),
    ("400 adzuna html", lambda: respond(400, ADZUNA_400_HTML)),
    ("401 epo bad", lambda: respond(401, EPO_401_BAD)),
    ("401 epo no client", lambda: respond(401, EPO_401_NO_CLIENT)),
    ("403 generic", lambda: respond(403, "forbidden")),
    ("403 epo blocked", lambda: respond(403, EPO_403_BLOCKED)),
    ("403 epo quota", lambda: respond(403, "", {"X-Rejection-Reason": "IndividualQuotaPerHour"})),
    ("429", lambda: respond(429, NYT_429_QUOTA, {"Retry-After": "60"})),
    ("500", lambda: respond(500, "server error")),
    ("302", lambda: respond(302, "", {"Location": "https://elsewhere.example/x"})),
    ("418", lambda: respond(418, "teapot")),
    ("timeout", lambda: raising(httpx.ReadTimeout("timed out"))),
    ("dns", lambda: raising(httpx.ConnectError("nodename nor servname provided"))),
    # A provider echoing the credential straight back at us in an error body
    # is the nastiest leak path, because nothing in our own code put it there.
    ("body echoes the key", lambda: respond(401, f'{{"error":"bad key {SENTINEL}"}}')),
    ("body echoes both", lambda: respond(400, f"<html>{SENTINEL} and {SENTINEL_2}</html>")),
)


@pytest.mark.parametrize("key", KEYED_KEYS)
@pytest.mark.parametrize("path_name,factory", FAILURE_PATHS, ids=[p[0] for p in FAILURE_PATHS])
def test_sentinel_credential_never_appears_in_any_output(
    key: str, path_name: str, factory: Callable[[], httpx.MockTransport]
) -> None:
    """**The property this whole script lives or dies by.**

    A credential pre-flight that prints the credential while explaining the
    failure is worse than no pre-flight: the key ends up in a terminal
    scrollback, a CI log, a pasted issue. So every failure path is driven with
    a known sentinel credential and the sentinel is asserted absent from every
    string a caller could possibly see -- the table, the JSON, the dataclass
    `repr`, and the formatted form of anything raised.

    Parametrised over the cross product of sources and failure modes so that a
    new probe or a new outcome cannot be added without being checked here.
    """
    report = _sync(run(key, factory()))

    surfaces = {
        "detail": report.detail,
        "action": report.action,
        "endpoint": report.endpoint,
        "rate_limit": report.rate_limit,
        "repr": repr(report),
        "as_dict": json.dumps(report.as_dict()),
        "table": vk.render_table([report]),
        "json": vk.render_json([report]),
    }
    for name, text in surfaces.items():
        for secret in (SENTINEL, SENTINEL_2):
            assert secret not in text, (
                f"{key} / {path_name}: credential leaked into {name}"
            )


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_sentinel_never_appears_on_the_success_path_either(key: str) -> None:
    """A passing run prints more, not less, so it needs the same guarantee."""
    report = _sync(run(key, respond(200, GOOD_200[key], {"X-Ratelimit-Remain": "599"})))
    assert report.outcome is Outcome.WORKING
    for text in (vk.render_table([report]), vk.render_json([report]), repr(report)):
        for secret in (SENTINEL, SENTINEL_2):
            assert secret not in text


def test_a_probe_scrubs_another_sources_credential_too() -> None:
    """The scrub set is wider than the probe's own credentials, on purpose.

    This test exists because an earlier version was narrower and leaked: a body
    echoing a value the probe had not itself sent went straight into the
    `detail` string. A scrub that only covers the values it expected to see is
    one surprise away from being no scrub at all, so every probe now scrubs
    every credential visible in the environment.
    """
    # Companies House never sends the Adzuna app id, but it must still mask it.
    report = _sync(
        run(
            "companies_house",
            respond(401, f'{{"error":"unexpected echo of {SENTINEL_2}"}}'),
        )
    )
    assert SENTINEL_2 not in report.detail
    assert "***" in report.detail


def test_the_epo_bearer_token_is_treated_as_a_secret_too() -> None:
    """A token bought with the key is as much a credential as the key. It is
    registered as a secret the moment it is parsed, before any report is
    built."""
    token = "BEARER-TOKEN-must-never-be-printed-9999"
    body = json.dumps({"access_token": token, "expires_in": "1200"})
    report = _sync(run("epo", respond(200, body)))
    assert report.outcome is Outcome.WORKING
    for text in (vk.render_table([report]), vk.render_json([report]), repr(report)):
        assert token not in text


def test_the_query_string_credentials_are_redacted_from_the_endpoint() -> None:
    """NYT and Adzuna authenticate in the query string, so the URL is itself a
    secret and the recorded form must be masked.

    The mask is asserted in its displayed `***` form rather than the
    `%2A%2A%2A` that `_redact_url` emits: `urlencode` percent-encodes its own
    mask, and `Probe.endpoint` restores it afterwards so a human reading the
    table can see at a glance that the value was removed.
    """
    for key in ("nyt", "adzuna"):
        report = _sync(run(key, respond(200, GOOD_200[key])))
        assert SENTINEL not in report.endpoint
        assert SENTINEL_2 not in report.endpoint
        assert "***" in report.endpoint
        assert "%2A" not in report.endpoint


def test_a_transport_exception_carrying_the_url_is_redacted() -> None:
    """httpx embeds the request URL in several of its messages, and for NYT
    that URL carries the key."""
    leaky = httpx.ConnectError(
        f"failed to connect to https://api.nytimes.com/svc/x?api-key={SENTINEL}"
    )
    report = _sync(run("nyt", raising(leaky)))
    assert report.outcome is Outcome.NETWORK_ERROR
    for text in (report.detail, vk.render_table([report]), vk.render_json([report])):
        assert SENTINEL not in text


def test_a_short_credential_is_still_not_echoed_into_the_endpoint() -> None:
    """`_scrub` skips values under four characters, because a two-character
    'secret' would turn ordinary prose into asterisks. `_redact_url` does not
    have that limit, so a short query-string key is still masked -- which is
    the case that matters, since that is where the URL itself is the secret."""
    report = _sync(run("nyt", respond(200, NYT_200), env={"NYT_API_KEY": "ab"}))
    assert "ab" not in report.endpoint.split("api-key=")[-1]
    assert "***" in report.endpoint


# ==========================================================================
# 7. Exit code
# ==========================================================================


def test_exit_code_is_zero_when_every_credential_is_absent() -> None:
    """The fresh-clone state. A pre-flight that is red by default is a
    pre-flight nobody runs."""
    reports = _sync(vk.run_all(list(vk.keyed_sources()), transport=respond(200, "{}"), env={}))
    assert all(r.outcome is Outcome.NO_CREDENTIAL for r in reports)
    assert vk.exit_code(reports) == 0


def test_exit_code_is_zero_when_everything_works() -> None:
    reports = [_sync(run(key, respond(200, GOOD_200[key]))) for key in KEYED_KEYS]
    assert vk.exit_code(reports) == 0


def test_exit_code_is_zero_for_a_mix_of_working_and_absent() -> None:
    reports = [
        _sync(run("nyt", respond(200, NYT_200))),
        _sync(run("adzuna", respond(200, ADZUNA_200), env={})),
    ]
    assert {r.outcome for r in reports} == {Outcome.WORKING, Outcome.NO_CREDENTIAL}
    assert vk.exit_code(reports) == 0


@pytest.mark.parametrize("key", KEYED_KEYS)
def test_exit_code_is_non_zero_when_a_present_credential_is_broken(key: str) -> None:
    report = _sync(run(key, respond(401, "denied")))
    assert vk.exit_code([report]) != 0


def test_exit_code_is_non_zero_for_a_partial_credential() -> None:
    report = _sync(run("adzuna", respond(200, "{}"), env={"ADZUNA_APP_KEY": SENTINEL}))
    assert vk.exit_code([report]) != 0


def test_one_broken_source_fails_the_whole_check() -> None:
    reports = [
        _sync(run("nyt", respond(200, NYT_200))),
        _sync(run("adzuna", respond(200, ADZUNA_200), env={})),
        _sync(run("companies_house", respond(401, CH_401_BAD_KEY))),
    ]
    assert vk.exit_code(reports) == 1


def test_inconclusive_outcomes_do_not_fail_the_check_but_are_counted() -> None:
    """Deliberate: a check that goes red because you ran it twice in a minute
    gets ignored. But 'could not verify' must never read as 'verified'."""
    reports = [
        _sync(run("nyt", respond(429, NYT_429_QUOTA))),
        _sync(run("epo", raising(httpx.ReadTimeout("x")))),
    ]
    assert vk.exit_code(reports) == 0
    table = vk.render_table(reports)
    assert "2 could not be verified" in table
    assert "not a pass" in table


def test_exit_code_on_an_empty_selection_is_zero() -> None:
    assert vk.exit_code([]) == 0


# ==========================================================================
# 8. Output and CLI
# ==========================================================================


def test_table_lists_every_probed_source_with_a_status() -> None:
    reports = [_sync(run(key, respond(200, GOOD_200[key]))) for key in KEYED_KEYS]
    table = vk.render_table(reports)
    for report in reports:
        assert report.label[:34] in table
    assert table.count("WORKING") >= len(reports)
    assert "KEYED API CREDENTIAL CHECK" in table


def test_table_omits_the_what_to_do_section_when_everything_works() -> None:
    """A clean run should be quiet."""
    reports = [_sync(run(key, respond(200, GOOD_200[key]))) for key in KEYED_KEYS]
    assert "WHAT TO DO" not in vk.render_table(reports)


def test_table_includes_a_next_action_for_everything_that_is_not_working() -> None:
    reports = [
        _sync(run("nyt", respond(401, NYT_401_NO_PRODUCT))),
        _sync(run("adzuna", respond(200, "{}"), env={})),
    ]
    table = vk.render_table(reports)
    assert "WHAT TO DO" in table
    assert "Article Search" in table
    assert BY_KEY["adzuna"].signup in table


def test_json_output_is_valid_json_with_a_row_per_source() -> None:
    reports = [_sync(run(key, respond(401, "denied"))) for key in KEYED_KEYS]
    payload = json.loads(vk.render_json(reports))
    assert payload["exit_code"] == 1
    assert [row["source"] for row in payload["sources"]] == list(KEYED_KEYS)
    for row in payload["sources"]:
        assert row["outcome"] and row["verdict"] and row["detail"]
        assert set(row) >= {"source", "label", "outcome", "verdict", "detail",
                            "action", "http_status", "required_keys",
                            "missing_keys", "signup", "rate_limit"}


def test_json_summary_counts_every_verdict() -> None:
    reports = [
        _sync(run("nyt", respond(200, NYT_200))),
        _sync(run("adzuna", respond(200, "{}"), env={})),
        _sync(run("companies_house", respond(401, CH_401_BAD_KEY))),
        _sync(run("epo", respond(429, ""))),
    ]
    summary = json.loads(vk.render_json(reports))["summary"]
    assert summary == {"ok": 1, "absent": 1, "broken": 1, "inconclusive": 1}


def test_table_renders_with_no_sources_selected() -> None:
    assert "no sources selected" in vk.render_table([])


def test_table_reports_the_env_file_and_its_warnings_without_values() -> None:
    from crawler.credentials import LoadResult

    load = LoadResult(
        path=Path("/tmp/does-not-exist/.env"),
        applied=("NYT_API_KEY",),
        warnings=("/tmp/does-not-exist/.env is readable beyond its owner",),
    )
    table = vk.render_table([], load)
    assert "NYT_API_KEY" in table, "names are safe to print"
    assert "readable beyond its owner" in table


def test_only_flag_selects_a_single_source() -> None:
    assert [s.key for s in vk._select(["nyt"])] == ["nyt"]


def test_only_flag_is_repeatable() -> None:
    picked = [s.key for s in vk._select(["nyt", "epo"])]
    assert set(picked) == {"nyt", "epo"}


def test_only_flag_absent_means_every_keyed_source() -> None:
    assert [s.key for s in vk._select(None)] == list(KEYED_KEYS)
    assert [s.key for s in vk._select([])] == list(KEYED_KEYS)


def test_main_rejects_an_unknown_source_key() -> None:
    with pytest.raises(SystemExit) as caught:
        vk.main(["--only", "linkedin"])
    assert caught.value.code == 2, "argparse should refuse a non-keyed source"


def test_main_rejects_a_non_positive_timeout() -> None:
    with pytest.raises(SystemExit) as caught:
        vk.main(["--timeout", "0"])
    assert caught.value.code == 2


def test_main_runs_offline_and_exits_zero_with_no_credentials(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End to end through `main()`. With no credential set, no request is made,
    so this stays offline without needing a transport injected."""
    # Point the loader at an empty directory so a developer's real .env cannot
    # make this test touch the network.
    monkeypatch.setattr(vk, "load_env_file", lambda *a, **k: vk.LoadResult())
    code = vk.main([])
    assert code == 0
    out = capsys.readouterr().out
    assert "KEYED API CREDENTIAL CHECK" in out
    assert "no .env file found" in out
    for key in KEYED_KEYS:
        for name in BY_KEY[key].required_keys:
            assert name in out


def test_main_json_mode_emits_parseable_json(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vk, "load_env_file", lambda *a, **k: vk.LoadResult())
    code = vk.main(["--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 0
    assert len(payload["sources"]) == len(KEYED_KEYS)


def test_main_only_flag_narrows_what_is_probed(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vk, "load_env_file", lambda *a, **k: vk.LoadResult())
    vk.main(["--only", "nyt", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert [row["source"] for row in payload["sources"]] == ["nyt"]


def test_main_loads_the_env_file_before_reading_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`load_env_file()` must be the first thing `main()` does, or a key that
    exists only in .env is reported as absent -- the exact confusion this
    script was written to end."""
    calls: list[str] = []

    def fake_load(*_a: Any, **_k: Any) -> Any:
        calls.append("loaded")
        # Simulate .env seeding the environment, as the real loader does.
        monkeypatch.setenv("NYT_API_KEY", SENTINEL)
        return vk.LoadResult(path=Path("/tmp/.env"), applied=("NYT_API_KEY",))

    monkeypatch.setattr(vk, "load_env_file", fake_load)
    monkeypatch.setattr(
        vk, "run_all",
        lambda sources, **kw: _noop_reports(sources),
    )
    vk.main(["--only", "nyt"])
    assert calls == ["loaded"]
    assert "NYT_API_KEY" in capsys.readouterr().out


async def _noop_reports(sources: Any) -> list[Any]:
    import os

    return [
        vk.ProbeReport(
            source_key=s.key,
            label=s.label,
            outcome=Outcome.WORKING,
            detail=f"NYT_API_KEY set={bool(os.environ.get('NYT_API_KEY'))}",
        )
        for s in sources
    ]


# ==========================================================================
# 9. Posture: no scraping fallback, no live calls
# ==========================================================================


def test_no_probe_targets_a_host_outside_its_sources_registry_entry() -> None:
    """A probe that reached for a web UI when the API key was missing would be
    exactly the ToS violation the registry exists to prevent. Each probe's URL
    must stay on a host the registry lists for that source."""
    for key in KEYED_KEYS:
        source = BY_KEY[key]
        url = probe(key).url()
        host = httpx.URL(url).host
        assert host in source.hosts, f"{key} probes {host}, not in {source.hosts}"


def test_every_probe_url_is_https() -> None:
    """A credentialled request over cleartext would put Basic auth and bearer
    tokens on the wire in base64."""
    for key in KEYED_KEYS:
        assert httpx.URL(probe(key).url()).scheme == "https"


def test_a_probe_upgrades_a_cleartext_registry_base_to_https() -> None:
    """`tests/test_sources.py` already forbids a plaintext `api_base`, but a
    credential probe is the last place to trust that, so it is enforced here
    too. The EPO OPS docs still print `http://`."""
    import dataclasses

    plaintext = dataclasses.replace(BY_KEY["epo"], api_base="http://ops.epo.org/3.2")
    worker = vk.EpoOpsProbe(plaintext, FULL_ENV["epo"])
    assert worker.url().startswith("https://")


def test_the_script_source_contains_no_hardcoded_list_of_source_keys() -> None:
    """Coverage must come from the registry. A literal list of the four keys we
    happen to have today is how this silently stops covering a fifth."""
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "Access.KEYED_API" in text, "selection must filter on the access route"
    # PROBES maps class -> key via each class's own `source_key`, so the keys
    # are declared once, on the probe that implements them.
    assert "cls.source_key: cls" in text


# --------------------------------------------------------------------------
# asyncio helper
# --------------------------------------------------------------------------


def _sync(coro: Any) -> Any:
    """Run a coroutine to completion.

    `pytest.ini` sets `asyncio_mode = strict`, and these tests are ordinary
    synchronous functions that each drive one short coroutine, so a plain
    `asyncio.run` is clearer than marking several dozen tests async.
    """
    import asyncio

    return asyncio.run(coro)
