"""Connectors for sources whose sanctioned route is a credentialed API.

Four providers, four different authentication dialects, and that variety is the
whole reason this module exists as a unit:

* **Companies House** -- HTTP Basic, API key as the *username* with an **empty
  password**.
* **NYT Article Search** -- key in the **query string**, because the service
  accepts it nowhere else.
* **Adzuna** -- **two** credentials (`app_id` + `app_key`) as query parameters.
* **EPO OPS** -- **OAuth2 client-credentials**: trade a consumer key/secret for
  a short-lived bearer token, then cache it until it expires.

No credentials were available when this module was written, so the
authenticated branches are implemented from each provider's published API
documentation and unit-tested against a faked transport rather than live. The
**no-key path is the one that actually runs today**, and it is therefore the
path built and tested most carefully: every connector reports exactly which
environment variable is missing and where to get it, so an operator can act on
the message without reading this file.

Two invariants hold across all four, and both exist because a research tool
that leaks its own credentials into a report is worse than one that fails:

1. **A credential never reaches a `reason`, a `Finding`, a log line or an
   exception message.** Every outbound string goes through :func:`_scrub`, and
   query-string secrets are stripped from `raw_endpoint` by
   :func:`_redact_url` before a `Finding` ever sees it.
2. **Nothing raises out of a public method.** Transport failures, HTTP error
   statuses and malformed JSON all become `ConnectorResult(ok=False)`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Iterable, Mapping, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from crawler.contracts import USER_AGENT
from crawler.sources import BY_KEY, Source
from crawler.connectors.base import (
    ConnectorResult,
    Finding,
    credential,
    unavailable,
)

__all__ = [
    "CompaniesHouseConnector",
    "NytConnector",
    "AdzunaConnector",
    "EpoOpsConnector",
    "HttpConnectorBase",
    "ADZUNA_APP_ID_ENV",
    "EPO_OPS_SECRET_ENV",
    "basic_auth_header",
]


# --------------------------------------------------------------------------
# Policy constants
# --------------------------------------------------------------------------

RETRY_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
"""Statuses worth another attempt. 401/403 are deliberately absent: a rejected
credential is a stable answer, and retrying it looks like credential stuffing."""

MAX_RETRIES: Final[int] = 2
"""Retries *after* the first attempt, so three attempts at worst."""

DEFAULT_TIMEOUT: Final[float] = 20.0
RETRY_BACKOFF_BASE: Final[float] = 0.25

ADZUNA_APP_ID_ENV: Final[str] = "ADZUNA_APP_ID"
"""Adzuna's second credential.

`Source.env_key` holds exactly one variable name, and the registry spends it on
`ADZUNA_APP_KEY`. Adzuna needs an `app_id` as well, so this connector owns the
second name itself. See :class:`AdzunaConnector` for the friction this causes."""

EPO_OPS_SECRET_ENV: Final[str] = "EPO_OPS_SECRET"
"""EPO's consumer secret. Same single-`env_key` problem as Adzuna; see
:class:`EpoOpsConnector` for the combined `key:secret` fallback."""


# --------------------------------------------------------------------------
# Credential hygiene
# --------------------------------------------------------------------------

_REDACTED: Final[str] = "***"

_SECRET_QUERY_KEYS: Final[frozenset[str]] = frozenset(
    {"api-key", "api_key", "apikey", "app_key", "appkey", "app_id", "appid",
     "key", "token", "access_token", "secret", "client_secret"}
)
"""Query parameters whose values are secrets. NYT and Adzuna both authenticate
this way, so any URL built for display has to be filtered through this set."""


def _scrub(text: str, secrets: Iterable[str | None]) -> str:
    """Replace every known secret value in `text` with `***`.

    The last line of defence rather than the first: call sites are expected not
    to interpolate credentials into messages at all. But "expected not to" is
    not an invariant, and a key pasted into a crash report cannot be unpasted,
    so every reason string this module emits is scrubbed on the way out.

    Short values are skipped. A one- or two-character "secret" would match
    constantly and turn ordinary prose into asterisks, which destroys the
    diagnostic value of the message without protecting anything real.
    """
    out = text
    for s in secrets:
        if s and len(s) >= 4:
            out = out.replace(s, _REDACTED)
    return out


def _redact_url(url: str) -> str:
    """Return `url` with secret-bearing query parameters masked.

    `Finding.raw_endpoint` is written to the store and shown in reports, and for
    NYT and Adzuna the credential travels *in the query string*. Recording the
    request URL verbatim would therefore persist the key, which is precisely the
    failure this module is built to avoid.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return _REDACTED
    if not parts.query:
        return url
    pairs = [
        (k, _REDACTED if k.lower() in _SECRET_QUERY_KEYS else v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(pairs), parts.fragment)
    )


def basic_auth_header(username: str, password: str = "") -> str:
    """Build an HTTP Basic `Authorization` value.

    Spelled out rather than delegated to `httpx.BasicAuth` so that the
    empty-password case Companies House requires is visible and testable: the
    encoded payload is `username + ":" + password`, which for an empty password
    ends in a bare colon. See :class:`CompaniesHouseConnector`.
    """
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


# --------------------------------------------------------------------------
# Shared transport
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Reply:
    """The outcome of one HTTP exchange, with failures already flattened.

    `transport_error` is non-empty only when no response arrived at all; an
    error *status* is a successful exchange and lands in `status`.
    """

    status: int = 0
    text: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    transport_error: str = ""
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return not self.transport_error and 200 <= self.status < 300

    def json(self) -> Any:
        """Parse the body, raising `ValueError` on malformed JSON."""
        return json.loads(self.text)


class HttpConnectorBase:
    """Shared plumbing: one client, bounded retries, no leaks, never raises.

    Subclasses get `_get`/`_post` and the `_fail`/`_ok` helpers and are left to
    express only what is actually provider-specific.

    `transport` exists for tests: an `httpx.MockTransport` makes every
    authenticated path exercisable without a credential or a network, which is
    the only way these branches could be covered at all here.

    Public (rather than `_`-prefixed) because `connectors.patents` reuses it.
    Its Google Patents connector is a *crawl* route with no credential, but it
    needs identical timeout/retry/`aclose` behaviour, and duplicating that would
    let the two copies drift. It lives here because these two modules are the
    only implementation files in this package, so one of them has to host it.
    """

    #: Registry key, set by each subclass.
    source_key: str = ""

    def __init__(
        self,
        *,
        source: Source | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = MAX_RETRIES,
        user_agent: str = USER_AGENT,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self.source: Source = source or BY_KEY[self.source_key]
        self._timeout = float(timeout)
        self._retries = max(0, int(retries))
        self._user_agent = user_agent
        self._sleep = sleep
        self._transport = transport
        self._client = client
        self._owns_client = client is None
        self._requests = 0

    # ---- lifecycle -------------------------------------------------------

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": self._user_agent},
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        """Release the client. Safe to call more than once."""
        if self._client is not None and self._owns_client:
            try:
                await self._client.aclose()
            except Exception:  # pragma: no cover - defensive
                pass
        self._client = None

    # ---- requests --------------------------------------------------------

    async def _send(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
    ) -> _Reply:
        """One request plus bounded retries. Never raises.

        Retries cover `RETRY_STATUSES` and transport failures only. The delay is
        linear and small: these are polite single-tenant API calls, not a crawl,
        and a research run would rather fail fast than park a worker.
        """
        client = self._ensure_client()
        reply = _Reply()
        for attempt in range(self._retries + 1):
            self._requests += 1
            reply.attempts = attempt + 1
            try:
                resp = await client.request(
                    method, url, headers=dict(headers or {}), data=dict(data) if data else None
                )
            except Exception as exc:
                # The message may embed the URL, and for NYT/Adzuna the URL
                # carries the key -- so redact before keeping it.
                reply.transport_error = f"{type(exc).__name__}: {_redact_url(str(exc))}"
                reply.status = 0
            else:
                reply.transport_error = ""
                reply.status = resp.status_code
                reply.text = resp.text
                reply.headers = dict(resp.headers)
                if resp.status_code not in RETRY_STATUSES:
                    return reply
            if attempt < self._retries:
                await self._sleep(RETRY_BACKOFF_BASE * (attempt + 1))
        return reply

    async def _get(self, url: str, *, headers: Mapping[str, str] | None = None) -> _Reply:
        return await self._send("GET", url, headers=headers)

    async def _post(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
    ) -> _Reply:
        return await self._send("POST", url, headers=headers, data=data)

    # ---- result helpers --------------------------------------------------

    def _secrets(self) -> Sequence[str | None]:
        """Values that must never appear in output. Overridden by subclasses."""
        return ()

    def _fail(self, reason: str, *, requests: int = 0, elapsed: float = 0.0) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key,
            ok=False,
            reason=_scrub(reason, self._secrets()),
            needs_key=self.source.env_key,
            signup=self.source.signup,
            requests_made=requests,
            elapsed_s=elapsed,
        )

    def _ok(
        self,
        findings: list[Finding],
        *,
        reason: str = "",
        requests: int = 0,
        elapsed: float = 0.0,
    ) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key,
            ok=True,
            findings=findings,
            reason=_scrub(reason, self._secrets()),
            requests_made=requests,
            elapsed_s=elapsed,
        )

    def _missing_key(self, *names: str) -> ConnectorResult:
        """The no-key path: say which variable to set and where to get it.

        Named variables plus the signup URL go in the `reason` text itself, not
        only in the structured `needs_key`/`signup` fields, because the reason
        is what gets printed, logged and pasted into an issue.
        """
        wanted = [n for n in names if n] or [self.source.env_key or "a credential"]
        plural = "s" if len(wanted) > 1 else ""
        return unavailable(
            self.source,
            f"{self.source.label}: no credential configured. "
            f"Set environment variable{plural} {', '.join(wanted)} "
            f"-- obtain one at {self.source.signup}",
        )

    def _http_reason(self, reply: _Reply, what: str) -> str:
        """Human-readable cause for a failed exchange, with no credential in it."""
        if reply.transport_error:
            return f"{what} failed after {reply.attempts} attempt(s): {reply.transport_error}"
        code = reply.status
        if code in (401, 403):
            which = self.source.env_key or "the configured credential"
            where = f" Check it at {self.source.signup}" if self.source.signup else ""
            return (
                f"{what} rejected with HTTP {code}: the credential in {which} was refused "
                f"or lacks access (key value not shown).{where}"
            )
        if code == 404:
            return f"{what} returned HTTP 404: no such record at this endpoint"
        if code == 429:
            return (
                f"{what} returned HTTP 429 after {reply.attempts} attempt(s): "
                f"rate limit exceeded, back off and retry later"
            )
        if 500 <= code < 600:
            return (
                f"{what} returned HTTP {code} after {reply.attempts} attempt(s): "
                f"upstream server error"
            )
        return f"{what} returned unexpected HTTP {code}"

    def _parse_json(self, reply: _Reply, what: str) -> tuple[Any, str]:
        """`(payload, "")` or `(None, reason)`. Malformed JSON is never fatal.

        Providers return HTML error pages, truncated bodies and WAF
        interstitials with a 200 often enough that this has to be an ordinary
        branch rather than an exception path.
        """
        try:
            payload = reply.json()
        except ValueError as exc:
            snippet = reply.text[:120].replace("\n", " ")
            return None, (
                f"{what} returned a 200 whose body is not valid JSON ({exc}); "
                f"first bytes: {snippet!r}"
            )
        if payload is None:
            return None, f"{what} returned a JSON null body"
        return payload, ""

    def _parse_json_object(self, reply: _Reply, what: str) -> tuple[dict[str, Any] | None, str]:
        """Like :meth:`_parse_json`, but insists on a JSON *object*.

        Every provider here documents an object at the top level. Accepting a
        list or a bare scalar and then reaching for `.get("items")` on it would
        yield zero findings and `ok=True` -- a broken route reported as "nothing
        matched", which is the one failure mode a research tool must never have:
        silent under-reporting looks exactly like a true negative.
        """
        payload, bad = self._parse_json(reply, what)
        if bad:
            return None, bad
        if not isinstance(payload, dict):
            return None, (
                f"{what} returned a JSON {type(payload).__name__}, expected an object"
            )
        return payload, ""


def _text(value: Any) -> str:
    """Coerce a JSON scalar to a stripped string; containers become ''."""
    if value is None or isinstance(value, (dict, list)):
        return ""
    return str(value).strip()


def _as_list(value: Any) -> list[Any]:
    """OPS and friends return a bare object where one item exists and a list
    where several do. Normalising that is cheaper than branching everywhere."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


# --------------------------------------------------------------------------
# 1. Companies House
# --------------------------------------------------------------------------


class CompaniesHouseConnector(HttpConnectorBase):
    """UK company registry: search, profile, officers and filing history.

    **Authentication: HTTP Basic with the API key as the username and an empty
    password.** This is the detail that trips people up. The key is *not* a
    bearer token and *not* a query parameter; it goes in the username field of
    an ordinary Basic header, and the password half is deliberately blank. The
    encoded payload is therefore ``base64("<key>:")`` -- note the trailing
    colon with nothing after it. Sending the key as the *password*, or omitting
    the colon, both yield a 401 that looks exactly like a bad key.

    `Finding.url` is always the human-openable
    ``find-and-update.company-information.service.gov.uk`` permalink, never the
    `api.` endpoint: the API host answers only to a credentialed client, so an
    API URL in a citation is not something a reader can open. The endpoint is
    kept in `raw_endpoint` for debugging.
    """

    source_key = "companies_house"

    WEB_BASE: Final[str] = "https://find-and-update.company-information.service.gov.uk"

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._key = credential(self.source)

    def _secrets(self) -> Sequence[str | None]:
        return (self._key,)

    # ---- URL construction ------------------------------------------------

    @classmethod
    def company_url(cls, number: str) -> str:
        """The page a human opens to verify a claim about this company."""
        return f"{cls.WEB_BASE}/company/{number.strip().upper()}"

    @classmethod
    def officers_url(cls, number: str) -> str:
        return f"{cls.company_url(number)}/officers"

    @classmethod
    def filing_history_url(cls, number: str) -> str:
        return f"{cls.company_url(number)}/filing-history"

    def _auth_headers(self) -> dict[str, str]:
        # Basic auth, key as username, EMPTY password -> base64("<key>:").
        return {
            "Authorization": basic_auth_header(self._key or "", ""),
            "Accept": "application/json",
        }

    # ---- public API ------------------------------------------------------

    async def search(self, query: str, *, limit: int = 25, **kw: Any) -> ConnectorResult:
        """`/search/companies?q=` -- company name/number search."""
        if not self._key:
            return self._missing_key(self.source.env_key)
        start, n0 = time.monotonic(), self._requests
        items_per_page = max(1, min(int(limit), 100))
        url = (
            f"{self.source.api_base}/search/companies?"
            + urlencode({"q": query, "items_per_page": items_per_page})
        )
        reply = await self._get(url, headers=self._auth_headers())
        if not reply.ok:
            return self._fail(
                self._http_reason(reply, "Companies House company search"),
                requests=self._requests - n0,
                elapsed=time.monotonic() - start,
            )
        payload, bad = self._parse_json_object(reply, "Companies House company search")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        findings: list[Finding] = []
        for item in _as_list(payload.get("items")):
            if not isinstance(item, dict):
                continue
            number = _text(item.get("company_number"))
            if not number:
                continue
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=self.company_url(number),
                    title=_text(item.get("title")) or number,
                    published=_text(item.get("date_of_creation")) or None,
                    summary=_text(item.get("address_snippet")),
                    fields={
                        "company_number": number,
                        "company_status": _text(item.get("company_status")),
                        "company_type": _text(item.get("company_type")),
                        "date_of_creation": _text(item.get("date_of_creation")),
                        "date_of_cessation": _text(item.get("date_of_cessation")),
                        "address_snippet": _text(item.get("address_snippet")),
                        "kind": _text(item.get("kind")),
                    },
                    raw_endpoint=_redact_url(url),
                )
            )
            if len(findings) >= items_per_page:
                break
        total = payload.get("total_results")
        return self._ok(
            findings,
            reason=f"{len(findings)} of {total} matching companies"
            if isinstance(total, int) else f"{len(findings)} matching companies",
            requests=self._requests - n0,
            elapsed=time.monotonic() - start,
        )

    async def company(self, number: str) -> ConnectorResult:
        """`/company/{number}` -- the registered company profile."""
        if not self._key:
            return self._missing_key(self.source.env_key)
        start, n0 = time.monotonic(), self._requests
        num = number.strip().upper()
        url = f"{self.source.api_base}/company/{num}"
        reply = await self._get(url, headers=self._auth_headers())
        if not reply.ok:
            return self._fail(self._http_reason(reply, f"Companies House profile for {num}"),
                              requests=self._requests - n0, elapsed=time.monotonic() - start)
        payload, bad = self._parse_json(reply, f"Companies House profile for {num}")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        if not isinstance(payload, dict):
            return self._fail(
                f"Companies House profile for {num} returned {type(payload).__name__}, "
                f"expected a JSON object",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )

        address = payload.get("registered_office_address")
        finding = Finding(
            source_key=self.source.key,
            authority=self.source.authority,
            url=self.company_url(num),
            title=_text(payload.get("company_name")) or num,
            published=_text(payload.get("date_of_creation")) or None,
            summary=_format_address(address),
            fields={
                "company_number": _text(payload.get("company_number")) or num,
                "company_status": _text(payload.get("company_status")),
                "type": _text(payload.get("type")),
                "date_of_creation": _text(payload.get("date_of_creation")),
                "jurisdiction": _text(payload.get("jurisdiction")),
                "sic_codes": [_text(c) for c in _as_list(payload.get("sic_codes"))],
                "registered_office_address": address if isinstance(address, dict) else {},
                "has_insolvency_history": bool(payload.get("has_insolvency_history")),
                "has_charges": bool(payload.get("has_charges")),
                "accounts": payload.get("accounts") if isinstance(payload.get("accounts"), dict) else {},
            },
            raw_endpoint=_redact_url(url),
        )
        return self._ok([finding], reason=f"profile for {num}",
                        requests=self._requests - n0, elapsed=time.monotonic() - start)

    async def officers(self, number: str, *, limit: int = 35) -> ConnectorResult:
        """`/company/{number}/officers` -- current and resigned appointments."""
        if not self._key:
            return self._missing_key(self.source.env_key)
        start, n0 = time.monotonic(), self._requests
        num = number.strip().upper()
        url = (
            f"{self.source.api_base}/company/{num}/officers?"
            + urlencode({"items_per_page": max(1, min(int(limit), 100))})
        )
        reply = await self._get(url, headers=self._auth_headers())
        if not reply.ok:
            return self._fail(self._http_reason(reply, f"Companies House officers for {num}"),
                              requests=self._requests - n0, elapsed=time.monotonic() - start)
        payload, bad = self._parse_json_object(reply, f"Companies House officers for {num}")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        web_url = self.officers_url(num)
        findings: list[Finding] = []
        for item in _as_list(payload.get("items")):
            if not isinstance(item, dict):
                continue
            name = _text(item.get("name"))
            if not name:
                continue
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=web_url,
                    title=name,
                    published=_text(item.get("appointed_on")) or None,
                    summary=_text(item.get("officer_role")),
                    fields={
                        "company_number": num,
                        "name": name,
                        "officer_role": _text(item.get("officer_role")),
                        "appointed_on": _text(item.get("appointed_on")),
                        "resigned_on": _text(item.get("resigned_on")),
                        "nationality": _text(item.get("nationality")),
                        "occupation": _text(item.get("occupation")),
                        "country_of_residence": _text(item.get("country_of_residence")),
                        "address": item.get("address") if isinstance(item.get("address"), dict) else {},
                    },
                    raw_endpoint=_redact_url(url),
                )
            )
        return self._ok(findings, reason=f"{len(findings)} officers for {num}",
                        requests=self._requests - n0, elapsed=time.monotonic() - start)

    async def filing_history(
        self, number: str, category: str | None = None, *, limit: int = 25
    ) -> ConnectorResult:
        """`/company/{number}/filing-history` -- optionally one `category`.

        `category` is Companies House's own vocabulary (`accounts`,
        `confirmation-statement`, `capital`, `officers`, ...). It is passed
        through untouched so the caller is not limited by our guess at the list.
        """
        if not self._key:
            return self._missing_key(self.source.env_key)
        start, n0 = time.monotonic(), self._requests
        num = number.strip().upper()
        params: dict[str, Any] = {"items_per_page": max(1, min(int(limit), 100))}
        if category:
            params["category"] = category
        url = f"{self.source.api_base}/company/{num}/filing-history?" + urlencode(params)
        reply = await self._get(url, headers=self._auth_headers())
        if not reply.ok:
            return self._fail(
                self._http_reason(reply, f"Companies House filing history for {num}"),
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )
        payload, bad = self._parse_json_object(reply, f"Companies House filing history for {num}")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        web_url = self.filing_history_url(num)
        findings: list[Finding] = []
        for item in _as_list(payload.get("items")):
            if not isinstance(item, dict):
                continue
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=web_url,
                    title=_text(item.get("description")) or _text(item.get("type")) or "filing",
                    published=_text(item.get("date")) or None,
                    summary=_text(item.get("category")),
                    fields={
                        "company_number": num,
                        "transaction_id": _text(item.get("transaction_id")),
                        "category": _text(item.get("category")),
                        "type": _text(item.get("type")),
                        "date": _text(item.get("date")),
                        "description": _text(item.get("description")),
                        "pages": item.get("pages"),
                        "paper_filed": bool(item.get("paper_filed")),
                    },
                    raw_endpoint=_redact_url(url),
                )
            )
        note = f"{len(findings)} filings for {num}"
        if category:
            note += f" in category {category!r}"
        return self._ok(findings, reason=note, requests=self._requests - n0,
                        elapsed=time.monotonic() - start)


def _format_address(address: Any) -> str:
    if not isinstance(address, dict):
        return ""
    order = ("premises", "address_line_1", "address_line_2", "locality",
             "region", "postal_code", "country")
    return ", ".join(p for p in (_text(address.get(k)) for k in order) if p)


# --------------------------------------------------------------------------
# 2. New York Times
# --------------------------------------------------------------------------


class NytConnector(HttpConnectorBase):
    """NYT Article Search v2 -- the sanctioned route to NYT content.

    The registry records that `www.nytimes.com` allows our path in robots.txt
    and then 403s the request at the edge. Rather than argue with the edge, this
    uses the free Article Search API, which is what NYT publishes for exactly
    this purpose.

    **The API key travels in the query string.** That is not a choice: Article
    Search v2 accepts `api-key` as a query parameter and offers no header form,
    so a correct client has to put it there. The consequence is that the request
    URL is itself a secret, and this class treats it as one:

    * `Finding.raw_endpoint` holds the URL only after :func:`_redact_url`
      replaces the `api-key` value with `***`.
    * `reason` strings never interpolate the URL, and any transport exception
      text is redacted before it is kept.
    * **The request URL must never be logged.** There is deliberately no
      logging in this class; if logging is ever added, log
      `_redact_url(url)` and nothing else.

    `Finding.url` is the article's own `web_url`, which is the page a reader
    opens -- and the only citable URL here, since the API endpoint needs a key.
    """

    source_key = "nyt"

    ENDPOINT: Final[str] = "https://api.nytimes.com/svc/search/v2/articlesearch.json"
    PAGE_SIZE: Final[int] = 10
    """Article Search returns a fixed 10 hits per page; `limit` is applied by
    paging and then trimming, not by asking for a larger page."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._key = credential(self.source)

    def _secrets(self) -> Sequence[str | None]:
        return (self._key,)

    def _build_url(
        self,
        query: str,
        *,
        begin_date: str | None,
        end_date: str | None,
        fq: str | None,
        page: int,
        sort: str | None,
    ) -> str:
        params: dict[str, Any] = {"q": query}
        if begin_date:
            params["begin_date"] = begin_date   # YYYYMMDD
        if end_date:
            params["end_date"] = end_date       # YYYYMMDD
        if fq:
            params["fq"] = fq                   # Lucene filter, e.g. news_desk:("Business")
        if sort:
            params["sort"] = sort
        if page:
            params["page"] = page
        # api-key last, so a truncated log line is least likely to contain it.
        params["api-key"] = self._key or ""
        return f"{self.ENDPOINT}?{urlencode(params)}"

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        begin_date: str | None = None,
        end_date: str | None = None,
        fq: str | None = None,
        sort: str | None = None,
        **kw: Any,
    ) -> ConnectorResult:
        """Article Search by keyword, with optional date window and `fq` filter.

        `begin_date`/`end_date` are `YYYYMMDD` as the API requires. `fq` is
        passed through verbatim so the caller can use the full Lucene filter
        syntax (`fq=news_desk:("Business") AND glocations:("London")`).
        """
        if not self._key:
            return self._missing_key(self.source.env_key)
        start, n0 = time.monotonic(), self._requests
        want = max(1, int(limit))
        findings: list[Finding] = []
        hits: int | None = None
        pages = (want + self.PAGE_SIZE - 1) // self.PAGE_SIZE

        for page in range(pages):
            url = self._build_url(
                query, begin_date=begin_date, end_date=end_date,
                fq=fq, page=page, sort=sort,
            )
            safe_url = _redact_url(url)
            reply = await self._get(url, headers={"Accept": "application/json"})
            if not reply.ok:
                if findings:
                    break  # keep what we already have rather than discard it
                return self._fail(self._http_reason(reply, "NYT Article Search"),
                                  requests=self._requests - n0,
                                  elapsed=time.monotonic() - start)
            payload, bad = self._parse_json(reply, "NYT Article Search")
            if bad:
                if findings:
                    break
                return self._fail(bad, requests=self._requests - n0,
                                  elapsed=time.monotonic() - start)

            response = payload.get("response") if isinstance(payload, dict) else None
            if not isinstance(response, dict):
                status = _text(payload.get("status")) if isinstance(payload, dict) else ""
                return self._fail(
                    "NYT Article Search returned JSON without a 'response' object"
                    + (f" (status={status!r})" if status else ""),
                    requests=self._requests - n0, elapsed=time.monotonic() - start,
                )
            meta = response.get("meta")
            if isinstance(meta, dict) and isinstance(meta.get("hits"), int):
                hits = meta["hits"]

            docs = _as_list(response.get("docs"))
            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                web_url = _text(doc.get("web_url"))
                if not web_url:
                    continue
                headline = doc.get("headline")
                title = ""
                if isinstance(headline, dict):
                    title = _text(headline.get("main")) or _text(headline.get("print_headline"))
                byline = doc.get("byline")
                author = _text(byline.get("original")) if isinstance(byline, dict) else ""
                findings.append(
                    Finding(
                        source_key=self.source.key,
                        authority=self.source.authority,
                        url=web_url,
                        title=title or web_url,
                        published=_text(doc.get("pub_date")) or None,
                        summary=_text(doc.get("abstract")) or _text(doc.get("snippet")),
                        body=_text(doc.get("lead_paragraph")),
                        fields={
                            "author": author,
                            "section_name": _text(doc.get("section_name")),
                            "news_desk": _text(doc.get("news_desk")),
                            "document_type": _text(doc.get("document_type")),
                            "type_of_material": _text(doc.get("type_of_material")),
                            "word_count": doc.get("word_count"),
                            "_id": _text(doc.get("_id")),
                        },
                        # Redacted: the raw URL carries the api-key.
                        raw_endpoint=safe_url,
                    )
                )
                if len(findings) >= want:
                    break
            if len(findings) >= want or len(docs) < self.PAGE_SIZE:
                break

        findings = findings[:want]
        return self._ok(
            findings,
            reason=f"{len(findings)} articles"
            + (f" of {hits} total hits" if hits is not None else ""),
            requests=self._requests - n0,
            elapsed=time.monotonic() - start,
        )


# --------------------------------------------------------------------------
# 3. Adzuna
# --------------------------------------------------------------------------


class AdzunaConnector(HttpConnectorBase):
    """Adzuna job postings -- hiring volume as a leading expansion indicator.

    **Two credentials, one registry slot.** Adzuna authenticates with an
    `app_id` *and* an `app_key`, both as query parameters. `Source` has a single
    `env_key` field and the registry spends it on `ADZUNA_APP_KEY`, so this
    connector reads `ADZUNA_APP_ID` from the environment itself (see
    :data:`ADZUNA_APP_ID_ENV`). Consequences worth knowing:

    * `sources.present_keys()` and `sources.available()` consider Adzuna usable
      as soon as `ADZUNA_APP_KEY` is set, but a request with only the key
      returns HTTP 400. The registry cannot express "needs both", so this
      connector re-checks and reports both names in its no-key reason.
    * `ConnectorResult.needs_key` is likewise a single string and will name only
      `ADZUNA_APP_KEY`; the full requirement is in `reason`.

    The endpoint was measured returning HTTP 400 "missing key" without
    credentials, which confirms it exists and that the path below is right.

    `Finding.url` is the posting's `redirect_url` -- Adzuna's own outbound link
    to the advert, which is what a human can actually open.
    """

    source_key = "adzuna"

    WEB_BASE: Final[str] = "https://www.adzuna.co.uk"

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._key = credential(self.source)
        self._app_id = os.environ.get(ADZUNA_APP_ID_ENV, "").strip() or None

    def _secrets(self) -> Sequence[str | None]:
        return (self._key, self._app_id)

    def _missing(self) -> ConnectorResult | None:
        """Which of the two credentials are absent, if any."""
        missing = [n for n, v in ((ADZUNA_APP_ID_ENV, self._app_id),
                                  (self.source.env_key, self._key)) if not v]
        return self._missing_key(*missing) if missing else None

    @classmethod
    def search_url(cls, query: str, where: str | None = None) -> str:
        """Human-openable Adzuna results page, for citing an aggregate count.

        A count has no single posting behind it, so `counts()` cites the search
        page a reader can open to see the same number.
        """
        params: dict[str, str] = {"q": query}
        if where:
            params["loc"] = where
        return f"{cls.WEB_BASE}/search?{urlencode(params)}"

    def _build_url(
        self,
        query: str,
        *,
        country: str,
        where: str | None,
        results_per_page: int,
        max_days_old: int | None,
        page: int = 1,
    ) -> str:
        params: dict[str, Any] = {
            "app_id": self._app_id or "",
            "app_key": self._key or "",
            "what": query,
            "results_per_page": results_per_page,
        }
        if where:
            params["where"] = where
        if max_days_old:
            params["max_days_old"] = int(max_days_old)
        base = self.source.api_base.rstrip("/")
        return f"{base}/jobs/{country.strip().lower()}/search/{page}?{urlencode(params)}"

    async def search(
        self,
        query: str,
        *,
        country: str = "gb",
        where: str | None = None,
        limit: int = 25,
        max_days_old: int | None = None,
        **kw: Any,
    ) -> ConnectorResult:
        """`/jobs/{country}/search/1` -- individual postings."""
        missing = self._missing()
        if missing is not None:
            return missing
        start, n0 = time.monotonic(), self._requests
        per_page = max(1, min(int(limit), 50))
        url = self._build_url(query, country=country, where=where,
                              results_per_page=per_page, max_days_old=max_days_old)
        reply = await self._get(url, headers={"Accept": "application/json"})
        if not reply.ok:
            return self._fail(self._http_reason(reply, "Adzuna job search"),
                              requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        payload, bad = self._parse_json(reply, "Adzuna job search")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        if not isinstance(payload, dict):
            return self._fail(
                f"Adzuna job search returned {type(payload).__name__}, expected a JSON object",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )

        safe_url = _redact_url(url)
        findings: list[Finding] = []
        for item in _as_list(payload.get("results")):
            if not isinstance(item, dict):
                continue
            redirect = _text(item.get("redirect_url"))
            if not redirect:
                continue
            company = item.get("company")
            location = item.get("location")
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=redirect,
                    title=_text(item.get("title")) or redirect,
                    published=_text(item.get("created")) or None,
                    summary=_text(item.get("description")),
                    fields={
                        "company": _text(company.get("display_name")) if isinstance(company, dict) else "",
                        "location": _text(location.get("display_name")) if isinstance(location, dict) else "",
                        "location_area": [_text(a) for a in _as_list(location.get("area"))]
                        if isinstance(location, dict) else [],
                        "category": _text(item.get("category", {}).get("label"))
                        if isinstance(item.get("category"), dict) else "",
                        "contract_type": _text(item.get("contract_type")),
                        "contract_time": _text(item.get("contract_time")),
                        "salary_min": item.get("salary_min"),
                        "salary_max": item.get("salary_max"),
                        "salary_is_predicted": _text(item.get("salary_is_predicted")),
                        "adzuna_id": _text(item.get("id")),
                        "country": country.lower(),
                    },
                    raw_endpoint=safe_url,
                )
            )
            if len(findings) >= per_page:
                break
        total = payload.get("count")
        return self._ok(
            findings,
            reason=f"{len(findings)} postings"
            + (f" of {total} matching" if isinstance(total, int) else ""),
            requests=self._requests - n0,
            elapsed=time.monotonic() - start,
        )

    async def counts(
        self,
        query: str,
        where: str | None = None,
        *,
        country: str = "gb",
        max_days_old: int | None = None,
    ) -> ConnectorResult:
        """Hiring **volume** only: the API's `count`, with no postings fetched.

        Volume by location is the actual signal -- "is this company staffing up
        in Bristol?" is answered by a number, not by twenty adverts. So this
        asks for `results_per_page=1` and reads `count`, which makes it cheap
        enough to call across a grid of locations.

        Returns a `ConnectorResult` like every other public method (the
        never-raise contract applies here too). The integer lives at
        ``result.findings[0].fields["count"]``, and the finding cites the
        human-openable Adzuna search page for the same query.
        """
        missing = self._missing()
        if missing is not None:
            return missing
        start, n0 = time.monotonic(), self._requests
        url = self._build_url(query, country=country, where=where,
                              results_per_page=1, max_days_old=max_days_old)
        reply = await self._get(url, headers={"Accept": "application/json"})
        if not reply.ok:
            return self._fail(self._http_reason(reply, "Adzuna count"),
                              requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        payload, bad = self._parse_json(reply, "Adzuna count")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        # `bool` is a subclass of `int`, so a JSON `true` would otherwise sail
        # through and be reported as a hiring volume of 1.
        raw_count = payload.get("count") if isinstance(payload, dict) else None
        if not isinstance(raw_count, int) or isinstance(raw_count, bool):
            return self._fail(
                f"Adzuna count response has no integer 'count' field (got {raw_count!r})",
                requests=self._requests - n0, elapsed=time.monotonic() - start,
            )

        count = int(raw_count)
        label = f"{count} postings for {query!r}" + (f" in {where}" if where else "")
        finding = Finding(
            source_key=self.source.key,
            authority=self.source.authority,
            url=self.search_url(query, where),
            title=label,
            summary=label,
            fields={
                "count": count,
                "what": query,
                "where": where or "",
                "country": country.lower(),
                "max_days_old": max_days_old,
                "mean_salary": payload.get("mean"),
            },
            raw_endpoint=_redact_url(url),
        )
        return self._ok([finding], reason=label, requests=self._requests - n0,
                        elapsed=time.monotonic() - start)


# --------------------------------------------------------------------------
# 4. EPO OPS
# --------------------------------------------------------------------------


@dataclass(slots=True)
class _Token:
    """A bearer token and the monotonic deadline after which it is stale."""

    value: str
    expires_at: float

    def valid(self, now: float, *, skew: float) -> bool:
        return bool(self.value) and now + skew < self.expires_at


class EpoOpsConnector(HttpConnectorBase):
    """EPO Open Patent Services 3.2 -- OAuth2 client-credentials.

    Espacenet's HTML is a client-rendered app, so OPS is the real route. It is
    the only one of these four that needs a token exchange:

    1. `POST /auth/accesstoken` with `grant_type=client_credentials` and **HTTP
       Basic auth carrying `consumer_key:consumer_secret`**, which returns
       `{"access_token": ..., "expires_in": "1200"}`.
    2. `GET /rest-services/published-data/search?q=<CQL>` with
       `Authorization: Bearer <token>`.

    The token is cached with its expiry (:meth:`_token`) so a run that touches
    EPO fifty times performs one auth call, not fifty. `expires_in` arrives as a
    string in practice, so it is coerced; a safety margin
    (:data:`EXPIRY_SKEW`) means we refresh slightly early rather than send a
    token that expires mid-flight. A 401 on a search triggers exactly one
    re-auth, covering a token revoked server-side before its stated expiry --
    one retry, not a loop, so bad credentials fail instead of hammering.

    **Two credentials, one registry slot** -- the same friction as Adzuna.
    `EPO_OPS_KEY` holds the consumer key and :data:`EPO_OPS_SECRET_ENV` the
    secret. As a convenience, `EPO_OPS_KEY` may instead hold `"key:secret"` in
    one value, since EPO's developer portal presents them as a pair.

    **The scheme is forced to `https://`.** The registry now stores
    `https://ops.epo.org/3.2` -- it previously stored `http://`, copying EPO's
    own docs, which would have put Basic auth and a bearer token on the wire
    in base64 for anything between us and Munich to read. That is fixed at
    source, and `test_no_registry_api_base_is_plain_http` keeps it fixed. The
    upgrade below stays as defence in depth: it costs one string comparison,
    and it means a future registry edit or a self-hosted override cannot
    reintroduce cleartext credentials.
    """

    source_key = "epo"

    AUTH_PATH: Final[str] = "/auth/accesstoken"
    SEARCH_PATH: Final[str] = "/rest-services/published-data/search"
    ESPACENET: Final[str] = "https://worldwide.espacenet.com/patent/search"
    EXPIRY_SKEW: Final[float] = 30.0
    DEFAULT_TTL: Final[float] = 1200.0
    """OPS tokens last 20 minutes; used when `expires_in` is absent or unparseable."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, **kw: Any) -> None:
        super().__init__(**kw)
        self._clock = clock
        self._token_cache: _Token | None = None
        self._auth_calls = 0
        raw_key = credential(self.source)
        secret = os.environ.get(EPO_OPS_SECRET_ENV, "").strip() or None
        # "key:secret" in one variable is accepted because the portal shows the
        # pair together and operators paste it that way.
        if raw_key and secret is None and ":" in raw_key:
            head, _, tail = raw_key.partition(":")
            raw_key, secret = head.strip() or None, tail.strip() or None
        self._consumer_key = raw_key
        self._consumer_secret = secret

    def _secrets(self) -> Sequence[str | None]:
        tok = self._token_cache.value if self._token_cache else None
        return (self._consumer_key, self._consumer_secret, tok)

    @property
    def base(self) -> str:
        """Registry base with the scheme forced to HTTPS (see class docstring)."""
        base = self.source.api_base.rstrip("/")
        if base.startswith("http://"):
            return "https://" + base[len("http://"):]
        return base

    @property
    def auth_calls(self) -> int:
        """Number of token exchanges performed. Introspection for tests/metrics."""
        return self._auth_calls

    def _missing(self) -> ConnectorResult | None:
        missing = [n for n, v in ((self.source.env_key, self._consumer_key),
                                  (EPO_OPS_SECRET_ENV, self._consumer_secret)) if not v]
        return self._missing_key(*missing) if missing else None

    # ---- token flow ------------------------------------------------------

    async def _fetch_token(self) -> tuple[_Token | None, str]:
        """One `/auth/accesstoken` exchange. `(token, "")` or `(None, reason)`."""
        self._auth_calls += 1
        reply = await self._post(
            f"{self.base}{self.AUTH_PATH}",
            headers={
                # Basic auth over the consumer key/secret pair, as OPS requires.
                "Authorization": basic_auth_header(
                    self._consumer_key or "", self._consumer_secret or ""
                ),
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data={"grant_type": "client_credentials"},
        )
        if not reply.ok:
            return None, self._http_reason(reply, "EPO OPS token request")
        payload, bad = self._parse_json(reply, "EPO OPS token request")
        if bad:
            return None, bad
        if not isinstance(payload, dict):
            return None, "EPO OPS token request returned a non-object JSON body"
        value = _text(payload.get("access_token"))
        if not value:
            return None, "EPO OPS token response contained no 'access_token'"
        try:
            # OPS sends expires_in as a string ("1200"); tolerate both forms.
            ttl = float(payload.get("expires_in", self.DEFAULT_TTL))
        except (TypeError, ValueError):
            ttl = self.DEFAULT_TTL
        if ttl <= 0:
            ttl = self.DEFAULT_TTL
        return _Token(value=value, expires_at=self._clock() + ttl), ""

    async def _token(self, *, force: bool = False) -> tuple[str, str]:
        """Cached bearer token. `(token, "")` or `("", reason)`.

        `force=True` discards the cache, which is how the single post-401
        re-auth is expressed.
        """
        cached = self._token_cache
        if not force and cached is not None and cached.valid(self._clock(), skew=self.EXPIRY_SKEW):
            return cached.value, ""
        token, reason = await self._fetch_token()
        if token is None:
            return "", reason
        self._token_cache = token
        return token.value, ""

    # ---- search ----------------------------------------------------------

    @classmethod
    def espacenet_url(cls, publication: str) -> str:
        """Human-openable Espacenet page for a publication number."""
        return f"{cls.ESPACENET}?{urlencode({'q': f'pn={publication}'})}"

    async def search(
        self,
        query: str,
        *,
        limit: int = 25,
        begin: int = 1,
        **kw: Any,
    ) -> ConnectorResult:
        """`published-data/search?q=<CQL>` -- CQL over EPO's bibliographic data.

        `query` is passed through as CQL, so assignee-by-location queries work
        as documented: ``pa="4c medical" and pa="us"``, ``ti=valve and
        pd within "2019 2021"``, and so on. Encoding it for the caller would
        mean reimplementing CQL, and getting that subtly wrong is worse than
        passing the provider's own query language through.
        """
        missing = self._missing()
        if missing is not None:
            return missing
        start, n0 = time.monotonic(), self._requests

        token, reason = await self._token()
        if not token:
            return self._fail(reason, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        end = max(1, int(begin)) + max(1, int(limit)) - 1
        url = f"{self.base}{self.SEARCH_PATH}?" + urlencode(
            {"q": query, "Range": f"{max(1, int(begin))}-{end}"}
        )
        reply = await self._get(
            url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}
        )
        if reply.status == 401 and not reply.transport_error:
            # Token refused: it may have been revoked before its stated expiry.
            # Re-auth exactly once, then accept the answer.
            token, reason = await self._token(force=True)
            if not token:
                return self._fail(reason, requests=self._requests - n0,
                                  elapsed=time.monotonic() - start)
            reply = await self._get(
                url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}
            )
        if not reply.ok:
            return self._fail(self._http_reason(reply, "EPO OPS published-data search"),
                              requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        payload, bad = self._parse_json(reply, "EPO OPS published-data search")
        if bad:
            return self._fail(bad, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)

        findings, note = _parse_ops_search(payload, self.source, _redact_url(url))
        if note and not findings:
            return self._fail(note, requests=self._requests - n0,
                              elapsed=time.monotonic() - start)
        return self._ok(findings, reason=note or f"{len(findings)} publications",
                        requests=self._requests - n0, elapsed=time.monotonic() - start)


def _parse_ops_search(
    payload: Any, source: Source, endpoint: str
) -> tuple[list[Finding], str]:
    """Walk OPS's deeply namespaced search envelope.

    The shape is
    `ops:world-patent-data > ops:biblio-search > ops:search-result >
    ops:publication-reference[] > document-id > {country, doc-number, kind}`,
    and every level may be a single object instead of a list when it holds one
    item. Each `get` is therefore defensive: a schema surprise should cost a
    finding, not the run.
    """
    if not isinstance(payload, dict):
        return [], f"EPO OPS search returned {type(payload).__name__}, expected a JSON object"
    world = payload.get("ops:world-patent-data")
    if not isinstance(world, dict):
        return [], "EPO OPS search response lacks 'ops:world-patent-data'"
    biblio = world.get("ops:biblio-search")
    if not isinstance(biblio, dict):
        return [], "EPO OPS search response lacks 'ops:biblio-search'"
    total = _text(biblio.get("@total-result-count"))
    result = biblio.get("ops:search-result")
    refs = _as_list(result.get("ops:publication-reference")) if isinstance(result, dict) else []

    findings: list[Finding] = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        doc = ref.get("document-id")
        if not isinstance(doc, dict):
            continue
        country = _text(_inner(doc.get("country")))
        number = _text(_inner(doc.get("doc-number")))
        kind = _text(_inner(doc.get("kind")))
        if not (country and number):
            continue
        publication = f"{country}{number}{kind}"
        findings.append(
            Finding(
                source_key=source.key,
                authority=source.authority,
                url=EpoOpsConnector.espacenet_url(publication),
                title=publication,
                fields={
                    "publication": publication,
                    "country": country,
                    "doc_number": number,
                    "kind": kind,
                    "family_id": _text(ref.get("@family-id")),
                    "system": _text(ref.get("@system")),
                },
                raw_endpoint=endpoint,
            )
        )
    note = f"{len(findings)} publications" + (f" of {total} total" if total else "")
    return findings, note


def _inner(value: Any) -> Any:
    """OPS wraps scalars as `{"$": "US"}`. Unwrap when that is what we got."""
    if isinstance(value, dict):
        return value.get("$", "")
    return value
