#!/usr/bin/env python
"""Prove, per keyed source, whether the credential in `.env` actually works.

    .venv/bin/python scripts/verify_keys.py                     # table
    .venv/bin/python scripts/verify_keys.py --json               # machine form
    .venv/bin/python scripts/verify_keys.py --only nyt --only epo
    .venv/bin/python scripts/verify_keys.py --timeout 5

Why this exists
---------------
`scripts/check_sources.py` answers "is the variable set?". That is not the same
question as "does the credential work?", and the gap between them is where days
get lost: a key with a trailing newline, an Adzuna app id pasted into the app
key slot, or an NYT app whose Article Search product was never switched on all
look *set* and all fail at request time -- three hundred pages into a research
run, in a connector whose failure degrades to `ok=False` and keeps going.

So this makes exactly one real request per source and maps the answer to a
**cause** and a **next action**. Pass/fail alone would not be worth the request:
"401" does not tell an operator whether to regenerate the key, enable a product
on their app, or remove an IP restriction, and those are three different
afternoons.

Three properties this file is built around
------------------------------------------
1. **A credential value never leaves this process.** Every outbound string --
   table cell, JSON field, exception text, body excerpt -- is filtered through
   :func:`_scrub` and, where a URL is involved, :func:`_redact_url`, both reused
   from `crawler.connectors.keyed` rather than reimplemented. NYT and Adzuna
   authenticate *in the query string*, so for them the request URL is itself a
   secret and an un-redacted URL in an error message is a leak. EPO's bearer
   token is likewise added to the scrub set the moment it is parsed.
2. **One request per source, cheapest form available.** EPO OPS is metered in
   *bytes* (4 GB/week), so the EPO probe stops at the OAuth2 token exchange: a
   token proves the consumer key/secret pair is good, and fetching patent data
   afterwards would prove nothing further while spending quota. Companies House
   allows 600 requests / 5 minutes, so one `items_per_page=1` search is free in
   practice. Nothing here loops, pages, or retries a rejection -- retrying a 401
   proves nothing and looks like credential stuffing.
3. **An absent credential is not a failure.** It is the expected state of a
   fresh clone, and it exits 0. Only a credential that is *present and provably
   broken* exits non-zero -- see :func:`exit_code` for why 429 and a network
   timeout deliberately do not.

Scope
-----
The sources probed are derived from the registry (`access is Access.KEYED_API`),
never listed by hand, so adding a fifth keyed source cannot silently fall out of
coverage: :func:`missing_probes` reports it, loudly, at run time and in the test
suite. There is no scrape-the-web-UI fallback for a missing key anywhere in
here; these are documented public APIs used as their providers intend, and a
missing credential is reported, not worked around.

What was verified live (2026-12-08) and what was not
----------------------------------------------------
The no-credential and bad-credential error shapes below were observed by
sending credential-free and deliberately-bogus requests to all four providers,
because those cost nothing and need no key. The **success** shapes are taken
from each provider's documentation and from the parsers in
`crawler/connectors/keyed.py`; no live credential existed when this was written,
so the 200 branches are exercised against canned payloads in
`tests/test_verify_keys.py` and are the part of this file most likely to need a
correction once real keys land. Each classifier says in a comment which of the
two it is.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Mapping, Sequence

# Importable when run straight from the repo root without installing the
# package, matching scripts/smoke_open_apis.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

from crawler.contracts import USER_AGENT  # noqa: E402
from crawler.credentials import LoadResult, load_env_file  # noqa: E402
from crawler.sources import REGISTRY, Access, Source  # noqa: E402

# Reaching for two underscore-prefixed names is deliberate. The redaction rule
# has to be *one* implementation: a second copy in this file would drift from
# the connectors' copy, and the failure mode of drift here is a leaked key.
# `crawler.connectors.keyed` documents both as the module's outbound choke
# point, which is exactly the role they play below.
from crawler.connectors.keyed import (  # noqa: E402
    EPO_OPS_SECRET_ENV,
    _redact_url,
    _scrub,
    basic_auth_header,
)

__all__ = [
    "Outcome",
    "Verdict",
    "ProbeReport",
    "Reply",
    "Probe",
    "CompaniesHouseProbe",
    "NytProbe",
    "AdzunaProbe",
    "EpoOpsProbe",
    "PROBES",
    "all_credential_values",
    "keyed_sources",
    "probe_for",
    "missing_probes",
    "run_probe",
    "run_all",
    "render_table",
    "render_json",
    "exit_code",
    "main",
]

BOX: Final[str] = "=" * 76
RULE: Final[str] = "-" * 76

DEFAULT_TIMEOUT: Final[float] = 20.0

BODY_EXCERPT_CHARS: Final[int] = 160
"""How much of an unexpected body to show. Enough to recognise an HTML error
page or a fault envelope; short enough that a body which echoes a credential
back at us has little room to do damage before `_scrub` catches it."""

MAX_ATTEMPTS: Final[int] = 2
"""One request plus at most one retry, and the retry fires *only* on a
transport failure -- never on any HTTP status. A 401 is a stable answer, a 429
means stop, and a 5xx is the provider's problem; re-asking any of them spends
quota to learn nothing."""

_RATE_LIMIT_HEADERS: Final[tuple[str, ...]] = (
    # Companies House ships `X-Ratelimit-Remain` on the main API and
    # `X-Ratelimit-Remaining` on the document API -- their own forum confirms
    # the inconsistency was never fixed, so both spellings are read.
    "x-ratelimit-remain",
    "x-ratelimit-remaining",
    "x-ratelimit-limit",
    "x-ratelimit-window",
    "x-ratelimit-reset",
    # EPO OPS names the quota it refused you here (e.g. `AnonymousQuotaPerDay`,
    # `IndividualQuotaPerHour`, `ThrottlingControlQuota`).
    "x-rejection-reason",
    "retry-after",
)
"""Response headers worth surfacing. None of these can contain a credential,
which is why they are safe to print verbatim."""


# --------------------------------------------------------------------------
# Outcomes
# --------------------------------------------------------------------------


class Verdict(str, Enum):
    """What an outcome means for the exit code.

    Four states rather than two, because "I could not tell" is a real answer
    and collapsing it into either pass or fail makes the check lie. A pre-flight
    that reports success when the network was down is worse than one that admits
    it never found out.
    """

    OK = "ok"                      # credential present and proven to work
    ABSENT = "absent"              # no credential; the expected fresh state
    BROKEN = "broken"              # credential present and provably unusable
    INCONCLUSIVE = "inconclusive"  # reached the provider, learned nothing


class Outcome(str, Enum):
    """The specific cause, which is the whole point of this script."""

    NO_CREDENTIAL = "no_credential"
    PARTIAL_CREDENTIAL = "partial_credential"
    WORKING = "working"
    UNEXPECTED_SHAPE = "unexpected_shape"
    KEY_REJECTED = "key_rejected"
    PRODUCT_NOT_ENABLED = "product_not_enabled"
    KEY_NOT_ACTIVATED = "key_not_activated"
    ACCESS_FORBIDDEN = "access_forbidden"
    RATE_LIMITED = "rate_limited"
    NETWORK_ERROR = "network_error"
    SERVER_ERROR = "server_error"
    OUR_REQUEST_WRONG = "our_request_wrong"
    UNEXPECTED_STATUS = "unexpected_status"

    @property
    def verdict(self) -> Verdict:
        return _VERDICTS[self]

    @property
    def label(self) -> str:
        """Short, fixed-width-friendly form for the table."""
        return _LABELS[self]


_VERDICTS: Final[dict[Outcome, Verdict]] = {
    Outcome.NO_CREDENTIAL: Verdict.ABSENT,
    # Some-but-not-all is a configuration error the operator made and can fix
    # in ten seconds once told which variable is empty, so it fails loudly
    # rather than being filed with "not configured yet".
    Outcome.PARTIAL_CREDENTIAL: Verdict.BROKEN,
    Outcome.WORKING: Verdict.OK,
    # Their key is fine and OUR parser is wrong. It still fails the check: the
    # connector would return zero findings with `ok=True`, and silent
    # under-reporting is indistinguishable from a true negative in a report.
    Outcome.UNEXPECTED_SHAPE: Verdict.BROKEN,
    Outcome.KEY_REJECTED: Verdict.BROKEN,
    Outcome.PRODUCT_NOT_ENABLED: Verdict.BROKEN,
    Outcome.KEY_NOT_ACTIVATED: Verdict.BROKEN,
    Outcome.ACCESS_FORBIDDEN: Verdict.BROKEN,
    # Not a credential problem: the provider recognised us well enough to count
    # our requests. Reported, but it must not fail a pre-flight -- a check that
    # goes red because you ran it twice in a minute gets ignored, and an
    # ignored check is worth nothing.
    Outcome.RATE_LIMITED: Verdict.INCONCLUSIVE,
    Outcome.NETWORK_ERROR: Verdict.INCONCLUSIVE,
    Outcome.SERVER_ERROR: Verdict.INCONCLUSIVE,
    # Our URL, parameters or headers are wrong -- a bug in this repo, and the
    # one failure the operator cannot fix by visiting a signup page.
    Outcome.OUR_REQUEST_WRONG: Verdict.BROKEN,
    # Not transient and not understood. Passing on "no idea" would defeat the
    # purpose of running a pre-flight at all.
    Outcome.UNEXPECTED_STATUS: Verdict.BROKEN,
}

_LABELS: Final[dict[Outcome, str]] = {
    Outcome.NO_CREDENTIAL: "NO KEY",
    Outcome.PARTIAL_CREDENTIAL: "PARTIAL KEY",
    Outcome.WORKING: "WORKING",
    Outcome.UNEXPECTED_SHAPE: "SHAPE CHANGED",
    Outcome.KEY_REJECTED: "KEY REJECTED",
    Outcome.PRODUCT_NOT_ENABLED: "NOT ENABLED",
    Outcome.KEY_NOT_ACTIVATED: "NOT ACTIVE",
    Outcome.ACCESS_FORBIDDEN: "FORBIDDEN",
    Outcome.RATE_LIMITED: "RATE LIMITED",
    Outcome.NETWORK_ERROR: "NETWORK",
    Outcome.SERVER_ERROR: "UPSTREAM DOWN",
    Outcome.OUR_REQUEST_WRONG: "OUR BUG",
    Outcome.UNEXPECTED_STATUS: "ODD STATUS",
}


@dataclass(frozen=True, slots=True)
class ProbeReport:
    """One source's result. Every string here is already scrubbed.

    Built only through :meth:`Probe.report`, which is what guarantees that --
    putting the scrub on the construction path rather than trusting each call
    site to remember means a future probe author cannot leak by omission.
    """

    source_key: str
    label: str
    outcome: Outcome
    detail: str = ""
    action: str = ""
    status: int = 0
    required_keys: tuple[str, ...] = ()
    missing_keys: tuple[str, ...] = ()
    signup: str = ""
    rate_limit: str = ""
    endpoint: str = ""
    requests_made: int = 0

    @property
    def verdict(self) -> Verdict:
        return self.outcome.verdict

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source_key,
            "label": self.label,
            "outcome": self.outcome.value,
            "verdict": self.verdict.value,
            "detail": self.detail,
            "action": self.action,
            "http_status": self.status or None,
            "required_keys": list(self.required_keys),
            "missing_keys": list(self.missing_keys),
            "signup": self.signup,
            "rate_limit": self.rate_limit,
            "endpoint": self.endpoint,
            "requests_made": self.requests_made,
        }


# --------------------------------------------------------------------------
# One HTTP exchange
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Reply:
    """A flattened exchange. `error` is non-empty only if nothing arrived."""

    status: int = 0
    body: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    error: str = ""
    error_kind: str = ""
    attempts: int = 0

    def header(self, name: str) -> str:
        lower = name.lower()
        for k, v in self.headers.items():
            if k.lower() == lower:
                return v
        return ""

    def json(self) -> Any:
        """Parsed body, or `None` if it is not JSON.

        Returning `None` rather than raising is not laziness: three of these
        four providers answer an error with something other than JSON -- Adzuna
        serves an HTML page on a malformed request, EPO OPS answers in XML --
        so "not JSON" is an ordinary branch here, not an exception.
        """
        try:
            return json.loads(self.body)
        except (ValueError, TypeError):
            return None


async def _exchange(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    data: Mapping[str, str] | None = None,
    secrets: Sequence[str] = (),
) -> Reply:
    """Send one request, retrying at most once and only on a transport failure.

    Never raises: a probe that dies on `ConnectError` cannot report "network",
    which is one of the outcomes the operator most needs to be able to tell
    apart from "bad key".
    """
    last = Reply()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = await client.request(
                method, url, headers=dict(headers or {}), data=dict(data) if data else None
            )
        except Exception as exc:
            # httpx embeds the request URL in several of its exception
            # messages, and for NYT and Adzuna the URL carries the credential.
            # Redact the URL form, then scrub the literal values as a backstop.
            last = Reply(
                error=_scrub(_redact_url(str(exc)), secrets)[:BODY_EXCERPT_CHARS]
                or type(exc).__name__,
                error_kind=type(exc).__name__,
                attempts=attempt,
            )
            if attempt < MAX_ATTEMPTS:
                continue
            return last
        return Reply(
            status=resp.status_code,
            body=resp.text,
            headers=dict(resp.headers),
            attempts=attempt,
        )
    return last


def _rate_limit_note(reply: Reply) -> str:
    """Compact summary of whatever rate-limit headers the provider sent.

    Read by name from a fixed list rather than guessed, and surfaced even on a
    success: Companies House's `X-Ratelimit-Remain` is the one genuinely useful
    number in a passing run, since it tells the operator how much of the
    600-per-5-minutes window a research crawl has left.
    """
    bits = [
        f"{name.removeprefix('x-')}={value}"
        for name in _RATE_LIMIT_HEADERS
        if (value := reply.header(name))
    ]
    return "; ".join(bits)


def all_credential_values(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Every credential value visible in `env`, for any source in the registry.

    Used to widen each probe's scrub set beyond its own credentials -- see
    :meth:`Probe.secrets`. Reads `required_keys` across the whole registry, so
    a source that gains a second variable is covered without an edit here.
    """
    source_env = os.environ if env is None else env
    names = {name for source in REGISTRY for name in source.required_keys}
    return tuple(
        value for name in sorted(names) if (value := (source_env.get(name) or "").strip())
    )


def _excerpt(text: str, secrets: Sequence[str]) -> str:
    """A short, single-line, scrubbed slice of a body we did not expect."""
    flat = re.sub(r"\s+", " ", text or "").strip()
    cut = flat[:BODY_EXCERPT_CHARS]
    if len(flat) > BODY_EXCERPT_CHARS:
        cut += "..."
    return _scrub(cut, secrets)


def _xml_message(body: str) -> str:
    """Pull `<message>` out of an EPO OPS fault.

    OPS answers the token endpoint with `application/xml` on failure and JSON
    on success -- verified live -- so this is the only way to read the cause.
    A regex rather than a parser because the document is one element deep and
    pulling in an XML parser to read it would be the larger risk.
    """
    match = re.search(r"<message>\s*(.*?)\s*</message>", body or "", re.S | re.I)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def _apigee_fault(body: str) -> tuple[str, str]:
    """`(errorcode, faultstring)` from an Apigee fault envelope, or `("","")`.

    NYT's developer portal runs on Apigee -- confirmed live, by the two
    `oauth.v2.*` error codes it returns to a credential-free and to a bogus-key
    request. Apigee's own guidance is to **branch on `errorcode`, not on
    `faultstring`**, because the human text is free to change; the faultstring
    is read only to show the operator what the provider actually said.
    """
    payload = Reply(body=body).json()
    if not isinstance(payload, dict):
        return "", ""
    fault = payload.get("fault")
    if not isinstance(fault, dict):
        return "", ""
    detail = fault.get("detail")
    code = detail.get("errorcode") if isinstance(detail, dict) else ""
    return (str(code or "").strip(), str(fault.get("faultstring") or "").strip())


# --------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------


class Probe:
    """One source's credential check: resolve, request once, classify.

    Subclasses supply `request()` and `classify()`. The base class owns
    credential resolution, the absent/partial decision, redaction and report
    construction, so a provider-specific subclass contains only what is
    genuinely provider-specific -- which is where the real knowledge lives, and
    where it is worth reading.
    """

    source_key: str = ""
    what: str = ""
    """Human name of the call made, for messages."""

    def __init__(self, source: Source, env: Mapping[str, str] | None = None) -> None:
        self.source = source
        self.env: Mapping[str, str] = os.environ if env is None else env
        self._extra_secrets: list[str] = []

    # ---- credentials -----------------------------------------------------

    def value(self, name: str) -> str:
        return (self.env.get(name) or "").strip()

    def credentials(self) -> tuple[dict[str, str], tuple[str, ...]]:
        """`({var: value}, missing_var_names)`.

        The default reads `Source.required_keys` straight from the registry, so
        a source that grows a second credential is handled without touching
        this file.
        """
        found: dict[str, str] = {}
        missing: list[str] = []
        for name in self.source.required_keys:
            value = self.value(name)
            if value:
                found[name] = value
            else:
                missing.append(name)
        return found, tuple(missing)

    def secrets(self) -> tuple[str, ...]:
        """Every value that must never appear in output.

        Deliberately wider than this probe's own credentials. It also covers
        every *other* source's credential visible in the environment, because
        the scrub is the last line of defence and it should not depend on
        having correctly guessed which values a given response could contain.
        A provider echoing a parameter back, a probe that one day sends the
        wrong variable, or a `.env` that repeats one value across two names all
        stop being leak paths for the price of a few more string replacements.

        Also includes anything a probe learned mid-flight -- EPO's bearer token
        is registered here the instant it is parsed, because a token is as much
        a credential as the key that bought it.
        """
        found, _ = self.credentials()
        return (*found.values(), *all_credential_values(self.env), *self._extra_secrets)

    def remember_secret(self, value: str) -> None:
        if value:
            self._extra_secrets.append(value)

    # ---- the request -----------------------------------------------------

    @property
    def base(self) -> str:
        """Registry `api_base`, with the scheme forced to HTTPS.

        `tests/test_sources.py` already forbids a cleartext `api_base`, so this
        is belt and braces -- but a credential probe is the last place to send
        Basic auth over plaintext if someone edits the registry, and the cost
        of being sure is one string comparison.
        """
        base = self.source.api_base.rstrip("/")
        return "https://" + base[len("http://"):] if base.startswith("http://") else base

    def endpoint(self) -> str:
        """Redacted form of the URL probed, safe to print and to store.

        `_redact_url` rebuilds the query with `urlencode`, which percent-encodes
        its own `***` mask into `%2A%2A%2A`. That is perfectly redacted but reads
        like opaque data to a human squinting at a table, which invites the
        question "is that my key?". Restored to `***` for display only -- after
        the redaction, never instead of it.
        """
        return _redact_url(self.url()).replace("%2A%2A%2A", "***")

    def url(self) -> str:
        raise NotImplementedError

    async def request(self, client: httpx.AsyncClient) -> Reply:
        raise NotImplementedError

    # ---- classification --------------------------------------------------

    def classify(self, reply: Reply) -> ProbeReport:
        raise NotImplementedError

    def shape_ok(self, payload: Any) -> tuple[bool, str]:
        """Does a 200 body match what our connector actually parses?

        Deliberately checks the fields `crawler/connectors/keyed.py` reaches
        for, not the provider's full documented schema. The question being
        answered is "will the connector work", so the assumption under test has
        to be *our* assumption.
        """
        raise NotImplementedError

    # ---- report construction (the scrub choke point) ---------------------

    def report(
        self,
        outcome: Outcome,
        *,
        detail: str = "",
        action: str = "",
        reply: Reply | None = None,
        missing: tuple[str, ...] = (),
        requests_made: int = 0,
    ) -> ProbeReport:
        secrets = self.secrets()
        return ProbeReport(
            source_key=self.source.key,
            label=self.source.label,
            outcome=outcome,
            detail=_scrub(detail, secrets),
            action=_scrub(action, secrets),
            status=reply.status if reply else 0,
            required_keys=self.source.required_keys,
            missing_keys=missing,
            signup=self.source.signup,
            rate_limit=_rate_limit_note(reply) if reply else "",
            endpoint=_scrub(self.endpoint(), secrets),
            requests_made=requests_made,
        )

    # ---- shared branches -------------------------------------------------

    def ok_or_shape(self, reply: Reply) -> ProbeReport:
        """The 200 fork: right shape means working, wrong shape means our bug."""
        payload = reply.json()
        if payload is None:
            return self.report(
                Outcome.UNEXPECTED_SHAPE,
                detail=f"HTTP 200 but the body is not JSON: {_excerpt(reply.body, self.secrets())}",
                action=(
                    "The credential is accepted -- this is a bug or an outage on our "
                    "side of the parse, not a key problem. A WAF interstitial or an "
                    "HTML error page served with a 200 looks like this."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )
        good, note = self.shape_ok(payload)
        if good:
            return self.report(
                Outcome.WORKING,
                detail=f"HTTP 200, {note}" if note else "HTTP 200",
                reply=reply,
                requests_made=reply.attempts,
            )
        return self.report(
            Outcome.UNEXPECTED_SHAPE,
            detail=f"HTTP 200 but {note}",
            action=(
                f"The credential WORKS. This is OUR bug: the parser in "
                f"crawler/connectors/keyed.py expects a shape this response does not "
                f"have, so a research run would silently return zero findings with "
                f"ok=True. Fix the connector, not the key."
            ),
            reply=reply,
            requests_made=reply.attempts,
        )

    def generic(self, reply: Reply) -> ProbeReport:
        """Status branches with no provider-specific signal to go on."""
        code = reply.status
        if code == 429:
            return self.report(
                Outcome.RATE_LIMITED,
                detail=f"HTTP 429 from {self.what}: rate or quota limit, not a credential fault",
                action="Wait for the window to reset and run this again. Nothing to fix.",
                reply=reply,
                requests_made=reply.attempts,
            )
        if 500 <= code < 600:
            return self.report(
                Outcome.SERVER_ERROR,
                detail=f"HTTP {code} from {self.what}: the provider is erroring, "
                f"so the credential could not be tested",
                action="Not a credential problem. Try again later.",
                reply=reply,
                requests_made=reply.attempts,
            )
        if 300 <= code < 400:
            location = reply.header("location")
            return self.report(
                Outcome.UNEXPECTED_STATUS,
                detail=f"HTTP {code} redirect from {self.what}"
                + (f" to {_redact_url(location)}" if location else ""),
                action=(
                    "Redirects are deliberately NOT followed here: a cross-host "
                    "redirect would carry our Authorization header to a host we did "
                    "not choose. The endpoint in crawler/sources.py has most likely "
                    "moved and should be updated."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )
        if code in (401, 403):
            return self.report(
                Outcome.KEY_REJECTED,
                detail=f"HTTP {code} from {self.what}, with no recognised reason in the "
                f"body: {_excerpt(reply.body, self.secrets())}",
                action=f"Regenerate or re-copy the credential at {self.source.signup}",
                reply=reply,
                requests_made=reply.attempts,
            )
        return self.report(
            Outcome.UNEXPECTED_STATUS,
            detail=f"HTTP {code} from {self.what}: {_excerpt(reply.body, self.secrets())}",
            action="Unrecognised response. The credential is not confirmed working.",
            reply=reply,
            requests_made=reply.attempts,
        )


# ---- 1. Companies House --------------------------------------------------


class CompaniesHouseProbe(Probe):
    """`GET /search/companies?q=test&items_per_page=1`, HTTP Basic, empty password.

    The authentication detail that costs people an afternoon: the key is the
    Basic **username** and the password half is **empty**, so the encoded
    payload is `base64("<key>:")` with a trailing colon and nothing after it.
    Sending the key as the password yields a 401 identical to a wrong key.

    Verified live with a bogus key: a 401 carries both a JSON
    `{"error": ..., "type": "ch:service"}` body and a `ch-authentication-error`
    response header, and the two distinguish "we sent no header at all" from
    "the key was refused" -- the first of which would be *our* bug, since this
    probe always sends one.

    Also verified: the `X-Ratelimit-*` headers are present on a 200 and
    **absent on a 401**, so the rate-limit note has to be optional.

    `q=test&items_per_page=1` is the smallest useful call; an empty `items`
    list is a perfectly good answer and must not read as a failure, because
    what is under test is the credential, not the search term.
    """

    source_key = "companies_house"
    what = "Companies House company search"

    def url(self) -> str:
        return f"{self.base}/search/companies?q=test&items_per_page=1"

    async def request(self, client: httpx.AsyncClient) -> Reply:
        found, _ = self.credentials()
        key = found.get(self.source.env_key, "")
        return await _exchange(
            client,
            "GET",
            self.url(),
            # Key as username, EMPTY password -> base64("<key>:").
            headers={
                "Authorization": basic_auth_header(key, ""),
                "Accept": "application/json",
            },
            secrets=self.secrets(),
        )

    def shape_ok(self, payload: Any) -> tuple[bool, str]:
        # What CompaniesHouseConnector.search() parses: an object whose `items`
        # is a list, plus an optional integer `total_results`.
        if not isinstance(payload, dict):
            return False, f"the top level is a JSON {type(payload).__name__}, not an object"
        items = payload.get("items")
        if not isinstance(items, list):
            return False, "there is no 'items' list (CompaniesHouseConnector.search reads it)"
        total = payload.get("total_results")
        note = f"{len(items)} item(s) returned"
        if isinstance(total, int):
            note += f", total_results={total}"
        return True, note

    def classify(self, reply: Reply) -> ProbeReport:
        if reply.status == 200:
            return self.ok_or_shape(reply)

        payload = reply.json()
        body_error = str(payload.get("error") or "") if isinstance(payload, dict) else ""
        header_error = reply.header("ch-authentication-error")
        said = (header_error or body_error).strip()
        low = said.lower()

        if reply.status == 401:
            if "empty authorization" in low or "no authorisation" in low:
                # We always send a header, so this means ours was malformed.
                return self.report(
                    Outcome.OUR_REQUEST_WRONG,
                    detail=f"HTTP 401 '{said}' -- the server saw no usable Authorization header",
                    action=(
                        "This probe always sends one, so the header construction is at "
                        "fault, not the key. Check basic_auth_header() in "
                        "crawler/connectors/keyed.py."
                    ),
                    reply=reply,
                    requests_made=reply.attempts,
                )
            return self.report(
                Outcome.KEY_REJECTED,
                detail=f"HTTP 401 '{said or 'Invalid Authorization'}': the key was refused",
                action=(
                    f"Three causes, in order of likelihood: (1) a stray space or "
                    f"newline in {self.source.env_key}; (2) the key belongs to a "
                    f"*test/sandbox* application, which only works against "
                    f"api-sandbox.company-information.service.gov.uk -- register a "
                    f"LIVE application instead; (3) the key was revoked. "
                    f"Check at {self.source.signup}"
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if reply.status == 403:
            # Their forum is unambiguous that this is overwhelmingly an IP
            # restriction on the key rather than a bad key -- a materially
            # different fix, which is why it gets its own outcome.
            return self.report(
                Outcome.ACCESS_FORBIDDEN,
                detail=f"HTTP 403 from {self.what}: the key is recognised, this request is not",
                action=(
                    "Almost always the 'Restricted IPs' list on the application: "
                    "clear it, or add this machine's PUBLIC address (not its LAN "
                    "address). Shared cloud egress IPs are also sometimes blocked "
                    "wholesale. Companies House staff also attribute some 403s to "
                    "request rates, so pace the crawl if it recurs."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        return self.generic(reply)


# ---- 2. New York Times ---------------------------------------------------


class NytProbe(Probe):
    """`GET /search/v2/articlesearch.json?q=test&api-key=...` -- Article Search v2.

    **The key travels in the query string**, because Article Search accepts it
    nowhere else. The request URL is therefore itself a secret: it is never
    logged, and the form shown to the operator comes from `_redact_url`.

    Verified live without a credential: the portal is Apigee, and it answers
    `{"fault": {"faultstring": ..., "detail": {"errorcode": ...}}}` with
    `steps.oauth.v2.FailedToResolveAPIKey` for a missing key and
    `oauth.v2.InvalidApiKey` for a wrong one. That confirms Apigee's documented
    error set applies here, which is what makes the single most common NYT
    symptom diagnosable: a brand-new app does **not** have Article Search
    switched on, and Apigee reports that as a key/product mismatch
    (`InvalidApiKeyForGivenResource` / `InvalidAPICallAsNoApiProductMatchFound`)
    -- a 401 that looks exactly like a bad key but needs a checkbox, not a new
    key. Matching is on `errorcode`, per Apigee's own advice that the
    faultstring text may change.

    Cost: Article Search has a **fixed page size of 10** and no smaller form,
    so one page is the floor. NYT meters requests, not bytes, so that is fine,
    and no `fl=` field filter is used -- restricting the fields would hide
    exactly the shape drift this probe exists to catch.
    """

    source_key = "nyt"
    what = "NYT Article Search"

    def url(self) -> str:
        found, _ = self.credentials()
        key = found.get(self.source.env_key, "")
        # api-key last, so a truncated line is least likely to contain it.
        return f"{self.base}/search/v2/articlesearch.json?q=test&api-key={key}"

    async def request(self, client: httpx.AsyncClient) -> Reply:
        return await _exchange(
            client,
            "GET",
            self.url(),
            headers={"Accept": "application/json"},
            secrets=self.secrets(),
        )

    def shape_ok(self, payload: Any) -> tuple[bool, str]:
        # What NytConnector.search() parses: `response.docs` as a list, with
        # `response.meta.hits` read opportunistically.
        if not isinstance(payload, dict):
            return False, f"the top level is a JSON {type(payload).__name__}, not an object"
        response = payload.get("response")
        if not isinstance(response, dict):
            return False, "there is no 'response' object (NytConnector.search reads it)"
        docs = response.get("docs")
        if not isinstance(docs, list):
            return False, "'response.docs' is not a list (NytConnector.search iterates it)"
        meta = response.get("meta")
        hits = meta.get("hits") if isinstance(meta, dict) else None
        note = f"{len(docs)} doc(s) returned"
        if isinstance(hits, int):
            note += f", meta.hits={hits}"
        return True, note

    def classify(self, reply: Reply) -> ProbeReport:
        if reply.status == 200:
            return self.ok_or_shape(reply)

        code, faultstring = _apigee_fault(reply.body)
        low = code.lower()
        said = f" ({faultstring})" if faultstring else ""

        # Key resolves, but no API product on the app covers this path.
        if "noapiproductmatchfound" in low or "invalidapikeyforgivenresource" in low:
            return self.report(
                Outcome.PRODUCT_NOT_ENABLED,
                detail=f"HTTP {reply.status} {code or 'product mismatch'}{said}: the key is "
                f"real, but the app it belongs to does not have Article Search enabled",
                action=(
                    f"Do NOT regenerate the key -- it is fine. Open the app at "
                    f"{self.source.signup}, enable the 'Article Search API' product on "
                    f"it, save, and wait a minute. A newly created NYT app has every "
                    f"product OFF by default, which is the single most common cause of "
                    f"this exact 401."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if "failedtoresolveapikey" in low:
            return self.report(
                Outcome.OUR_REQUEST_WRONG,
                detail=f"HTTP {reply.status} {code}{said}: the server never saw an api-key "
                f"query parameter",
                action=(
                    "This probe always sends one, so our URL construction is at fault, "
                    "not the key. Check NytProbe.url() and NytConnector._build_url()."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if "not_approved" in low or "notactive" in low or "statusnotactive" in low:
            return self.report(
                Outcome.KEY_NOT_ACTIVATED,
                detail=f"HTTP {reply.status} {code}{said}: the key exists but its app or "
                f"developer account is not active yet",
                action=(
                    f"Nothing is wrong with the key value. Confirm the email on the "
                    f"account and check the app is approved at {self.source.signup}, "
                    f"then retry."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if "invalidapikey" in low:
            return self.report(
                Outcome.KEY_REJECTED,
                detail=f"HTTP {reply.status} {code}{said}: the key is not recognised",
                action=(
                    f"Re-copy the key from the app at {self.source.signup} into "
                    f"{self.source.env_key}; a trailing space or newline is the usual "
                    f"culprit. Note NYT issues one key per *app*, not per account."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if "ratelimit" in low or "spikearrest" in low or "quotaviolation" in low:
            per_minute = "spikearrest" in low
            return self.report(
                Outcome.RATE_LIMITED,
                detail=f"HTTP {reply.status} {code}{said}: "
                + ("per-minute burst limit" if per_minute else "quota exhausted"),
                action=(
                    "Not a credential problem. "
                    + (
                        "Space the requests out; NYT applies a per-minute spike arrest "
                        "as well as a daily quota."
                        if per_minute
                        else "The daily quota resets on NYT's own schedule; retry later."
                    )
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        return self.generic(reply)


# ---- 3. Adzuna -----------------------------------------------------------


class AdzunaProbe(Probe):
    """`GET /jobs/gb/search/1?app_id=..&app_key=..&results_per_page=1`.

    **Two credentials, both in the query string**, so the URL is a secret twice
    over. This is the partial-credential trap: `ADZUNA_APP_ID` and
    `ADZUNA_APP_KEY` are easy to paste into each other's slot, and the API
    cannot tell you which one is wrong.

    Verified live. With **neither** credential the API returns **HTTP 400 with
    an `text/html` body** -- an nginx error page, not JSON -- which is worth
    knowing because a client that assumes JSON on an error path breaks here.
    With bogus credentials it returns **HTTP 401** and JSON
    `{"display": "Authorisation failed", "exception": "AUTH_FAIL", ...}`. Since
    this probe only fires when both variables are set, a 400 means our
    parameters are malformed -- our bug, not theirs.
    """

    source_key = "adzuna"
    what = "Adzuna job search"

    APP_ID_ENV: Final[str] = "ADZUNA_APP_ID"

    def url(self) -> str:
        found, _ = self.credentials()
        app_id = found.get(self.APP_ID_ENV, "")
        app_key = found.get(self.source.env_key, "")
        return (
            f"{self.base}/jobs/gb/search/1"
            f"?app_id={app_id}&app_key={app_key}&results_per_page=1"
        )

    async def request(self, client: httpx.AsyncClient) -> Reply:
        return await _exchange(
            client,
            "GET",
            self.url(),
            headers={"Accept": "application/json"},
            secrets=self.secrets(),
        )

    def shape_ok(self, payload: Any) -> tuple[bool, str]:
        # What AdzunaConnector.search() and .counts() parse: `results` as a
        # list, and -- for counts() -- an integer `count` that is not a bool.
        if not isinstance(payload, dict):
            return False, f"the top level is a JSON {type(payload).__name__}, not an object"
        results = payload.get("results")
        if not isinstance(results, list):
            return False, "there is no 'results' list (AdzunaConnector.search iterates it)"
        count = payload.get("count")
        note = f"{len(results)} posting(s) returned"
        if isinstance(count, int) and not isinstance(count, bool):
            note += f", count={count}"
        else:
            # counts() is the method the research planner actually uses, and it
            # rejects a non-integer count -- so this is a real half-failure.
            return False, (
                f"'count' is {type(count).__name__}, not an int "
                f"(AdzunaConnector.counts requires an integer)"
            )
        return True, note

    def classify(self, reply: Reply) -> ProbeReport:
        if reply.status == 200:
            return self.ok_or_shape(reply)

        payload = reply.json()
        exception = str(payload.get("exception") or "") if isinstance(payload, dict) else ""
        display = str(payload.get("display") or "") if isinstance(payload, dict) else ""
        said = display or exception

        if reply.status == 401 or exception.upper() == "AUTH_FAIL":
            return self.report(
                Outcome.KEY_REJECTED,
                detail=f"HTTP {reply.status} {exception or 'authorisation failed'}"
                + (f" ('{said}')" if said and said != exception else "")
                + ": the id/key pair was refused",
                action=(
                    f"Adzuna will not say WHICH of the two is wrong, so check both. "
                    f"The commonest cause is the pair being swapped: {self.APP_ID_ENV} "
                    f"is the short numeric-looking 'Application ID' and "
                    f"{self.source.env_key} is the long hex 'Application Key'. "
                    f"Re-copy both from {self.source.signup}"
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if reply.status == 400:
            # Both variables are set (or we would not have sent this), so a 400
            # is about the shape of the request, not the credentials.
            return self.report(
                Outcome.OUR_REQUEST_WRONG,
                detail=f"HTTP 400 from {self.what}: the request was malformed. Body: "
                f"{_excerpt(reply.body, self.secrets())}",
                action=(
                    "Both credentials are set, so this is our parameter construction, "
                    "not the key. Note Adzuna serves this error as HTML, not JSON. "
                    "Check the country path segment and parameter names in "
                    "AdzunaConnector._build_url()."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        return self.generic(reply)


# ---- 4. EPO OPS ----------------------------------------------------------


class EpoOpsProbe(Probe):
    """`POST /auth/accesstoken` only -- the token exchange *is* the proof.

    OPS is OAuth2 client-credentials: HTTP Basic of `consumer_key:consumer_secret`
    is traded for a short-lived bearer token. **This probe stops there and makes
    no data call at all**, which is a cost decision rather than a shortcut: the
    OPS free tier is metered in *bytes* (4 GB/week), and a token that the server
    minted already proves the pair is valid, activated and unblocked. A
    subsequent patent query would spend quota to re-learn that. The one thing it
    would additionally prove -- that OPS will serve *data* to this account -- is
    reported honestly as untested rather than bought with quota.

    Verified live. The token endpoint answers failures in **XML**
    (`<error><code>401</code><message>...</message></error>`) and success in
    JSON, so the fault is read out of the XML: "Client identifier is required"
    when no Basic header arrived, "ClientId is Invalid" when the pair was
    refused. A 403 carries an `X-Rejection-Reason` header naming the quota or
    block that caused it, which separates "metered out" from "credential bad".

    **Two credentials, one registry slot**, and the combined `"key:secret"` form
    is accepted in `EPO_OPS_KEY` because the EPO portal shows the pair together
    and operators paste it that way. That split is replicated from
    `EpoOpsConnector.__init__` on purpose: if this file and the connector
    disagreed about what counts as a complete credential, the pre-flight would
    bless a configuration the connector then refuses, which is the exact failure
    this script exists to prevent.
    """

    source_key = "epo"
    what = "EPO OPS token request"

    AUTH_PATH: Final[str] = "/auth/accesstoken"

    def credentials(self) -> tuple[dict[str, str], tuple[str, ...]]:
        key_env = self.source.env_key
        raw = self.value(key_env)
        secret = self.value(EPO_OPS_SECRET_ENV)
        combined = False
        if raw and not secret and ":" in raw:
            head, _, tail = raw.partition(":")
            raw, secret = head.strip(), tail.strip()
            combined = True

        found: dict[str, str] = {}
        missing: list[str] = []
        if raw:
            found[key_env] = raw
        else:
            missing.append(key_env)
        if secret:
            # Name the variable the operator would have to set, even when the
            # value actually came out of the combined form, so the report never
            # claims a variable is populated when it is empty on disk.
            found[EPO_OPS_SECRET_ENV if not combined else f"{key_env} (secret half)"] = secret
        else:
            missing.append(EPO_OPS_SECRET_ENV)
        return found, tuple(missing)

    def _pair(self) -> tuple[str, str]:
        found, _ = self.credentials()
        key_env = self.source.env_key
        key = found.get(key_env, "")
        secret = found.get(EPO_OPS_SECRET_ENV) or found.get(f"{key_env} (secret half)") or ""
        return key, secret

    def url(self) -> str:
        return f"{self.base}{self.AUTH_PATH}"

    async def request(self, client: httpx.AsyncClient) -> Reply:
        key, secret = self._pair()
        return await _exchange(
            client,
            "POST",
            self.url(),
            headers={
                "Authorization": basic_auth_header(key, secret),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data={"grant_type": "client_credentials"},
            secrets=self.secrets(),
        )

    def shape_ok(self, payload: Any) -> tuple[bool, str]:
        # What EpoOpsConnector._fetch_token() parses: a non-empty
        # `access_token`, plus `expires_in` which OPS sends as a string.
        if not isinstance(payload, dict):
            return False, f"the top level is a JSON {type(payload).__name__}, not an object"
        token = payload.get("access_token")
        if not isinstance(token, str) or not token.strip():
            return False, (
                "there is no non-empty 'access_token' "
                "(EpoOpsConnector._fetch_token requires one)"
            )
        # The token is a credential from this moment on.
        self.remember_secret(token.strip())
        ttl = payload.get("expires_in")
        note = "bearer token issued"
        if ttl is not None:
            note += f", expires_in={ttl}"
        note += " -- no data call made, so 0 bytes of the 4 GB/week quota spent"
        return True, note

    def classify(self, reply: Reply) -> ProbeReport:
        if reply.status == 200:
            return self.ok_or_shape(reply)

        said = _xml_message(reply.body)
        low = said.lower()
        rejection = reply.header("x-rejection-reason")

        if reply.status == 401:
            if "required" in low or "is required" in low:
                return self.report(
                    Outcome.OUR_REQUEST_WRONG,
                    detail=f"HTTP 401 '{said}': OPS saw no client identifier",
                    action=(
                        "This probe always sends HTTP Basic, so the header construction "
                        "is at fault rather than the credential."
                    ),
                    reply=reply,
                    requests_made=reply.attempts,
                )
            return self.report(
                Outcome.KEY_REJECTED,
                detail=f"HTTP 401 '{said or 'ClientId is Invalid'}': the consumer "
                f"key/secret pair was refused",
                action=(
                    f"OPS will not say which half is wrong. Re-copy BOTH from the app "
                    f"at {self.source.signup} into {self.source.env_key} and "
                    f"{EPO_OPS_SECRET_ENV} (or paste them as 'key:secret' in "
                    f"{self.source.env_key} alone). Check you took the Consumer Key "
                    f"and Consumer Secret of an *app*, not your portal login."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        if reply.status == 403:
            if rejection and ("quota" in rejection.lower() or "throttl" in rejection.lower()):
                return self.report(
                    Outcome.RATE_LIMITED,
                    detail=f"HTTP 403 X-Rejection-Reason={rejection}: a quota or throttle "
                    f"refused the call, not the credential",
                    action=(
                        "Not a credential problem. OPS meters bytes per week as well as "
                        "requests per minute, and signals both this way; honour the "
                        "Retry-After header and run this again afterwards."
                    ),
                    reply=reply,
                    requests_made=reply.attempts,
                )
            return self.report(
                Outcome.ACCESS_FORBIDDEN,
                detail="HTTP 403"
                + (f" X-Rejection-Reason={rejection}" if rejection else "")
                + (f" '{said}'" if said else "")
                + ": the credential is known but this account cannot use it",
                action=(
                    "OPS blocks developer accounts that breach its fair-use terms, and "
                    "reports it as a 403 rather than a 401. The key value is likely "
                    "fine -- contact OPS support to have the account unblocked."
                ),
                reply=reply,
                requests_made=reply.attempts,
            )

        return self.generic(reply)


# --------------------------------------------------------------------------
# Coverage: derived from the registry, never hand-listed
# --------------------------------------------------------------------------

PROBES: Final[Mapping[str, type[Probe]]] = {
    cls.source_key: cls
    for cls in (CompaniesHouseProbe, NytProbe, AdzunaProbe, EpoOpsProbe)
}


def keyed_sources() -> tuple[Source, ...]:
    """Every source whose sanctioned route needs a credential.

    Derived from `REGISTRY` rather than hardcoded. Hardcoding the four keys we
    have today is the bug that makes a tool like this quietly stop covering a
    fifth source the day someone adds one -- it would simply never appear in the
    output, and nobody reads output for what is absent.
    """
    return tuple(s for s in REGISTRY if s.access is Access.KEYED_API)


def probe_for(source: Source) -> Probe | None:
    cls = PROBES.get(source.key)
    return cls(source) if cls is not None else None


def missing_probes() -> tuple[str, ...]:
    """Keyed sources with no probe. Checked at run time, not only in tests."""
    return tuple(s.key for s in keyed_sources() if s.key not in PROBES)


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


async def run_probe(
    probe: Probe,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    user_agent: str = USER_AGENT,
) -> ProbeReport:
    """Resolve, request at most once, classify. Never raises, never leaks.

    `transport` is the test seam: an `httpx.MockTransport` makes every branch
    below reachable with no network and no credential, which is the only way
    any of this could be covered before the keys exist.
    """
    found, missing = probe.credentials()

    # An absent credential costs no request and is not a failure.
    if missing and not found:
        return probe.report(
            Outcome.NO_CREDENTIAL,
            detail=f"{', '.join(missing)} not set",
            action=f"Obtain a credential at {probe.source.signup}, then set "
            f"{', '.join(missing)} in .env",
            missing=missing,
        )
    if missing:
        # The Adzuna/EPO trap: half a credential looks configured and fails at
        # request time, so name the empty variable precisely and spend nothing.
        return probe.report(
            Outcome.PARTIAL_CREDENTIAL,
            detail=f"{', '.join(missing)} not set, but "
            f"{', '.join(sorted(found))} is -- this source needs all of "
            f"{', '.join(probe.source.required_keys)}",
            action=f"Set {', '.join(missing)} in .env. No request was made, because a "
            f"half-credential is already known to fail.",
            missing=missing,
        )

    client = httpx.AsyncClient(
        timeout=timeout,
        transport=transport,
        headers={"User-Agent": user_agent},
        # Not followed on purpose: a cross-host redirect would forward our
        # Authorization header, or a query string containing the key, to a host
        # we never chose. A 3xx is reported as a finding instead.
        follow_redirects=False,
    )
    try:
        reply = await probe.request(client)
    except Exception as exc:  # pragma: no cover - _exchange already catches
        return probe.report(
            Outcome.NETWORK_ERROR,
            detail=_scrub(f"{type(exc).__name__}", probe.secrets()),
            action="Not a credential problem.",
        )
    finally:
        await client.aclose()

    if reply.error:
        timed_out = "timeout" in reply.error_kind.lower()
        connect = "connect" in reply.error_kind.lower()
        cause = (
            "timed out"
            if timed_out
            else "could not connect (DNS failure, refused, or no route)"
            if connect
            else "transport failure"
        )
        return probe.report(
            Outcome.NETWORK_ERROR,
            detail=f"{probe.what} {cause} after {reply.attempts} attempt(s): "
            f"{reply.error_kind}",
            action="Not a credential problem. Check connectivity, any proxy, and "
            "whether the host is reachable, then run this again.",
            reply=reply,
            requests_made=reply.attempts,
        )

    return probe.classify(reply)


async def run_all(
    sources: Sequence[Source],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    env: Mapping[str, str] | None = None,
) -> list[ProbeReport]:
    """Probe each source in turn.

    Sequential rather than concurrent, deliberately: four requests do not need
    parallelism, and running them one at a time keeps this well inside every
    provider's rate limit no matter how often an operator re-runs it.
    """
    out: list[ProbeReport] = []
    for source in sources:
        cls = PROBES.get(source.key)
        if cls is None:
            out.append(
                ProbeReport(
                    source_key=source.key,
                    label=source.label,
                    outcome=Outcome.OUR_REQUEST_WRONG,
                    detail="no probe is registered for this keyed source",
                    action="Add one to PROBES in scripts/verify_keys.py; until then this "
                    "credential is never verified.",
                    required_keys=source.required_keys,
                    signup=source.signup,
                )
            )
            continue
        out.append(
            await run_probe(cls(source, env), transport=transport, timeout=timeout)
        )
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def exit_code(reports: Sequence[ProbeReport]) -> int:
    """Non-zero only when a credential is present and provably broken.

    An absent key must not fail the check: on a fresh clone every key is absent,
    and a pre-flight that is red by default is a pre-flight nobody runs. A 429
    or a timeout does not fail it either -- neither shows the credential to be
    bad, and failing on them would make the result depend on the weather. Both
    are still printed, and `INCONCLUSIVE` is counted out loud in the summary so
    "could not verify" never reads as "verified".
    """
    return 1 if any(r.verdict is Verdict.BROKEN for r in reports) else 0


def render_table(reports: Sequence[ProbeReport], load: LoadResult | None = None) -> str:
    """The default human output, in `check_sources.py`'s house style."""
    lines: list[str] = [BOX, "KEYED API CREDENTIAL CHECK", BOX]
    if load is not None:
        lines.append(f"  .env            : {load.summary()}")
        for warning in load.warnings:
            lines.append(f"  !  {warning}")
    lines.append("")

    if not reports:
        lines += ["  no sources selected", BOX]
        return "\n".join(lines)

    width = min(max(max(len(r.label) for r in reports), 6), 34)
    lines.append(f"  {'source':{width}}  {'status':13}  detail")
    lines.append(RULE)
    for r in reports:
        detail = r.detail or "-"
        if r.rate_limit:
            detail += f"  [{r.rate_limit}]"
        lines.append(f"  {r.label[:width]:{width}}  {r.outcome.label:13}  {detail}")
    lines.append("")

    todo = [r for r in reports if r.verdict is not Verdict.OK]
    if todo:
        lines += ["WHAT TO DO", RULE]
        for r in todo:
            lines.append(f"  {r.label}  [{r.outcome.label}]")
            if r.action:
                for chunk in _wrap(r.action, 70):
                    lines.append(f"     {chunk}")
            if r.missing_keys:
                lines.append(f"     missing: {', '.join(r.missing_keys)}")
            if r.signup and r.verdict is Verdict.ABSENT:
                lines.append(f"     signup : {r.signup}")
            lines.append("")

    broken = sum(1 for r in reports if r.verdict is Verdict.BROKEN)
    working = sum(1 for r in reports if r.verdict is Verdict.OK)
    absent = sum(1 for r in reports if r.verdict is Verdict.ABSENT)
    unknown = sum(1 for r in reports if r.verdict is Verdict.INCONCLUSIVE)
    lines.append(BOX)
    lines.append(
        f"  {working} working, {absent} with no credential, {broken} broken, "
        f"{unknown} could not be verified"
    )
    if unknown:
        lines.append("  'could not be verified' is not a pass -- re-run when it clears.")
    lines.append(
        f"  exit {exit_code(reports)}"
        + ("  (a credential is present and broken)" if broken else "  (nothing broken)")
    )
    lines.append(BOX)
    return "\n".join(lines)


def _wrap(text: str, width: int) -> list[str]:
    """Greedy wrap. Avoids `textwrap` so the output stays byte-predictable."""
    out: list[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


def render_json(reports: Sequence[ProbeReport], load: LoadResult | None = None) -> str:
    payload: dict[str, Any] = {
        "exit_code": exit_code(reports),
        "env_file": str(load.path) if load is not None and load.found else None,
        "env_warnings": list(load.warnings) if load is not None else [],
        "sources": [r.as_dict() for r in reports],
        "summary": {
            v.value: sum(1 for r in reports if r.verdict is v) for v in Verdict
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _select(only: Sequence[str] | None) -> list[Source]:
    sources = list(keyed_sources())
    if not only:
        return sources
    wanted = set(only)
    return [s for s in sources if s.key in wanted]


def main(argv: list[str] | None = None) -> int:
    # First thing, before anything reads os.environ: seed it from .env. The
    # real environment still wins, so `NYT_API_KEY=x scripts/verify_keys.py`
    # checks the key you typed, not the one on disk.
    load = load_env_file()

    ap = argparse.ArgumentParser(
        description="Check each KEYED_API credential against its provider, once.",
        epilog="Exits 0 when every source either works or has no credential; "
               "non-zero only when a credential is present and broken.",
    )
    ap.add_argument(
        "--only",
        action="append",
        metavar="SOURCE",
        choices=sorted(s.key for s in keyed_sources()),
        help="probe just this source; repeatable. One of: "
             + ", ".join(sorted(s.key for s in keyed_sources())),
    )
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SECONDS",
        help=f"per-request timeout (default {DEFAULT_TIMEOUT:g})",
    )
    args = ap.parse_args(argv)

    if args.timeout <= 0:
        ap.error("--timeout must be positive")

    gaps = missing_probes()
    sources = _select(args.only)
    reports = asyncio.run(run_all(sources, timeout=args.timeout))

    if args.json:
        print(render_json(reports, load))
    else:
        print(render_table(reports, load))
        if gaps:
            print(f"  WARNING: keyed sources with no probe: {', '.join(gaps)}")

    return exit_code(reports)


if __name__ == "__main__":
    sys.exit(main())
