"""GOV.UK and ONS connectors: UK policy, guidance and national statistics.

Both are genuinely open -- no key, no bot wall, no rate gate observed. That is
rare enough that it is worth saying why these are the preferred route over
crawling the same pages: the APIs hand back the fields already separated
(title, publication timestamp, document type, organisation) where the HTML would
need extraction and re-validation, and they are stable contracts rather than
markup that changes with the next design refresh.

What was measured live while building this (2026-12-07):

* ``https://www.gov.uk/api/search.json`` -> 200. Results carry **relative**
  ``link`` values (``/government/statistics/...``); every one of 50 sampled was
  relative, so the absolute URL has to be constructed. Filtering is
  ``filter_<field>=<value>``, repeatable to OR several values, and ordering is
  ``order=-public_timestamp``.
* ``https://www.gov.uk/api/content/<path>`` -> 200, clean JSON for any page.
* ``https://api.beta.ons.gov.uk/v1`` -> **live and working**. ``/v1/search?q=``
  searches the whole ONS site; ``/v1/datasets``, ``/v1/datasets/<id>/editions``
  and ``.../versions`` serve the dataset catalogue. The *older*
  ``https://api.ons.gov.uk/dataset`` is decommissioned (it answers 404 with a
  retirement notice dated 25/11/2024) -- do not use it.

A trap worth recording about GOV.UK search: a query with no matches does **not**
come back empty. Search falls back to fuzzy matching, so a nonsense query still
returns ten plausible documents with a large ``total``. Only a filter that
matches nothing (an unknown document type, say) produces ``total: 0``. So
"empty" is not a reliable signal that a term is absent from GOV.UK.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Mapping, Sequence

import httpx

from crawler.connectors.base import ConnectorResult, Finding
from crawler.contracts import USER_AGENT
from crawler.sources import BY_KEY, Source

__all__ = [
    "GovUkConnector",
    "OnsConnector",
    "GOVUK_SEARCH",
    "GOVUK_CONTENT",
    "ONS_BASE",
    "SEARCH_FIELDS",
]

GOVUK_SITE = "https://www.gov.uk"
GOVUK_SEARCH = "https://www.gov.uk/api/search.json"
GOVUK_CONTENT = "https://www.gov.uk/api/content"

ONS_BASE = "https://api.beta.ons.gov.uk/v1"
ONS_SITE = "https://www.ons.gov.uk"

SEARCH_FIELDS: tuple[str, ...] = (
    "title",
    "link",
    "description",
    "public_timestamp",
    "content_store_document_type",
    "organisations",
    "format",
)
"""Fields requested from GOV.UK search. Verified against a live call: search
returns *only* the fields asked for, plus its own ``index``/``es_score``/``_id``
bookkeeping. Omit ``link`` and there is no way to cite the result at all."""


class _Fetch(Exception):
    """Internal transport failure with a human-readable reason. Never escapes."""

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


class _JsonApi:
    """Shared HTTP behaviour for the two open UK APIs.

    Retries 429/5xx twice with exponential backoff, treats a non-JSON body as a
    terminal (non-retryable) failure, and converts every exception into
    `_Fetch`, which the public methods turn into ``ok=False``.
    """

    base_timeout: float = 20.0

    source: Source
    """Set by each subclass from the registry. Annotation only here, so the
    base class itself does not accidentally satisfy the Connector protocol."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        user_agent: str = USER_AGENT,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(timeout if timeout is not None else self.base_timeout),
            follow_redirects=True,
            headers={
                # Honest identification. Neither API gates on it, but a
                # research crawler that lies about who it is in one place will
                # lie about it everywhere.
                "User-Agent": user_agent,
                "Accept": "application/json",
                "Accept-Encoding": "gzip, deflate",
            },
        )
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._requests = 0

    async def _get_json(
        self, url: str, *, params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None
    ) -> Any:
        last = "no attempt made"
        for attempt in range(self._max_retries + 1):
            self._requests += 1
            try:
                resp = await self._client.get(url, params=params)
            except httpx.TimeoutException as exc:
                last = f"timeout after {self._client.timeout.read}s on {url}: {exc!r}"
            except httpx.HTTPError as exc:
                last = f"transport error on {url}: {type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 404:
                    raise _Fetch(f"HTTP 404 (not found) for {url}", status=404)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last = f"HTTP {resp.status_code} from {url}"
                    if attempt < self._max_retries:
                        await asyncio.sleep(self._backoff_base * (2**attempt))
                        continue
                    raise _Fetch(last, status=resp.status_code)
                if resp.status_code >= 400:
                    raise _Fetch(f"HTTP {resp.status_code} from {url}", status=resp.status_code)
                try:
                    return resp.json()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
                    raise _Fetch(
                        f"malformed JSON from {url}: {type(exc).__name__}: {exc}"
                    ) from exc
            if attempt < self._max_retries:
                await asyncio.sleep(self._backoff_base * (2**attempt))
        raise _Fetch(last)

    def _ok(self, findings: list[Finding], reason: str, started: float) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key, ok=True, findings=findings, reason=reason,
            requests_made=self._requests, elapsed_s=round(time.monotonic() - started, 3),
        )

    def _fail(self, exc: _Fetch, started: float) -> ConnectorResult:
        return ConnectorResult(
            source_key=self.source.key, ok=False, reason=exc.reason,
            requests_made=self._requests, elapsed_s=round(time.monotonic() - started, 3),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def govuk_url(link: str) -> str:
    """Absolutise a GOV.UK search ``link``.

    Search returns site-relative paths (``/government/statistics/foo``), and a
    `Finding.url` that is not absolute is not a citation -- nobody can open it.
    Absolute links are passed through unchanged: search occasionally points at
    an attachment on ``assets.publishing.service.gov.uk``, and rewriting that to
    ``www.gov.uk/https://...`` would be the worst of both worlds.
    """
    link = (link or "").strip()
    if not link:
        return ""
    if link.startswith(("http://", "https://")):
        return link
    return GOVUK_SITE + ("" if link.startswith("/") else "/") + link


class GovUkConnector(_JsonApi):
    """GOV.UK Search API + Content API. Open, no credential.

    Satisfies :class:`crawler.connectors.base.Connector`.
    """

    source: Source = BY_KEY["govuk"]

    async def search(
        self,
        query: str,
        *,
        limit: int = 25,
        document_types: Sequence[str] | None = None,
        order: str | None = None,
        organisations: Sequence[str] | None = None,
        fields: Sequence[str] = SEARCH_FIELDS,
        **_kw: Any,
    ) -> ConnectorResult:
        """Search GOV.UK.

        `document_types` filters on ``content_store_document_type``; pass several
        and they OR together, because GOV.UK reads a repeated
        ``filter_content_store_document_type`` as a set. Useful values measured
        from the live aggregation: ``national_statistics``,
        ``official_statistics``, ``guidance``, ``policy_paper``, ``press_release``,
        ``news_story``, ``research``, ``consultation_outcome``, ``speech``,
        ``corporate_report``. (``statistics`` is *not* one of them -- it matches
        nothing, which is an easy way to think the API is broken.)

        `order` is a sort key, e.g. ``"-public_timestamp"`` for recent-first.
        Leave it unset for relevance order.
        """
        started = time.monotonic()
        self._requests = 0
        if not (query or "").strip():
            return self._ok([], "empty query", started)

        params: list[tuple[str, Any]] = [
            ("q", query),
            ("count", str(max(0, min(limit, 1000)))),
            ("fields", ",".join(fields)),
        ]
        for dt in document_types or ():
            params.append(("filter_content_store_document_type", dt))
        for org in organisations or ():
            params.append(("filter_organisations", org))
        if order:
            params.append(("order", order))

        try:
            payload = await self._get_json(GOVUK_SEARCH, params=params)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001 -- degrade, never raise
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        endpoint = str(httpx.URL(GOVUK_SEARCH, params=params))
        results = payload.get("results") if isinstance(payload, dict) else None
        rows = [r for r in results if isinstance(r, dict)] if isinstance(results, list) else []

        findings: list[Finding] = []
        for row in rows[: max(0, limit)]:
            link = str(row.get("link") or row.get("_id") or "")
            url = govuk_url(link)
            if not url:
                continue
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=url,
                    title=str(row.get("title") or link),
                    published=str(row.get("public_timestamp") or "") or None,
                    summary=str(row.get("description") or ""),
                    fields={
                        "path": link,
                        "document_type": row.get("content_store_document_type"),
                        "format": row.get("format"),
                        "organisations": [
                            str(o.get("title") or o.get("slug") or "")
                            for o in (row.get("organisations") or [])
                            if isinstance(o, dict)
                        ],
                        "score": row.get("es_score"),
                        "match": "govuk_search",
                    },
                    raw_endpoint=endpoint,
                )
            )
        total = payload.get("total") if isinstance(payload, dict) else 0
        note = f"{len(findings)} of {total} GOV.UK results" if findings else "no GOV.UK results"
        return self._ok(findings, note, started)

    async def content(self, path: str, **_kw: Any) -> ConnectorResult:
        """Fetch one GOV.UK page through the Content API.

        `path` is the site path with or without a leading slash
        (``"vat-rates"``, ``"/government/organisations/hm-treasury"``). The body
        text lives under ``details``, whose shape varies by ``schema_name``;
        the common cases (``body``, and the ``parts`` of a guide) are flattened
        into ``Finding.body`` and the whole thing is left in ``fields`` so a
        caller that knows the schema can dig further.
        """
        started = time.monotonic()
        self._requests = 0
        clean = (path or "").strip().strip("/")
        if not clean:
            return self._fail(_Fetch("no GOV.UK path given"), started)
        url = f"{GOVUK_CONTENT}/{clean}"
        try:
            payload = await self._get_json(url)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        if not isinstance(payload, dict):
            return self._fail(
                _Fetch(f"unexpected payload type {type(payload).__name__} from {url}"), started
            )

        base_path = str(payload.get("base_path") or f"/{clean}")
        details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
        finding = Finding(
            source_key=self.source.key,
            authority=self.source.authority,
            url=govuk_url(base_path),
            title=str(payload.get("title") or clean),
            published=str(
                payload.get("public_updated_at") or payload.get("first_published_at") or ""
            ) or None,
            summary=str(payload.get("description") or ""),
            body=_govuk_body(details),
            fields={
                "path": base_path,
                "document_type": payload.get("document_type"),
                "schema_name": payload.get("schema_name"),
                "content_id": payload.get("content_id"),
                "first_published_at": payload.get("first_published_at"),
                "public_updated_at": payload.get("public_updated_at"),
                "locale": payload.get("locale"),
                "withdrawn": bool(payload.get("withdrawn_notice")),
                "organisations": [
                    str(o.get("title") or "")
                    for o in ((payload.get("links") or {}).get("organisations") or [])
                    if isinstance(o, dict)
                ],
                "details": details,
                "match": "govuk_content",
            },
            raw_endpoint=url,
        )
        return self._ok([finding], f"content for {base_path}", started)


def _govuk_body(details: Mapping[str, Any]) -> str:
    """Pull readable text out of a Content API ``details`` block.

    ``details`` is schema-dependent: a simple page has ``body``, a guide has
    ``parts[]`` each with its own ``body``, and plenty of schemas have neither.
    Handled here rather than at the call site so a caller never has to care
    which schema it asked for.
    """
    if not isinstance(details, Mapping):
        return ""
    body = details.get("body")
    if isinstance(body, str) and body.strip():
        return body
    if isinstance(body, list):  # some schemas give [{content_type, content}]
        chunks = [
            str(b.get("content") or "")
            for b in body
            if isinstance(b, dict) and "html" in str(b.get("content_type") or "")
        ]
        if any(chunks):
            return "\n".join(c for c in chunks if c)
    parts = details.get("parts")
    if isinstance(parts, list):
        out: list[str] = []
        for part in parts:
            if isinstance(part, dict):
                out.append(f"## {part.get('title', '')}\n{part.get('body', '')}")
        if out:
            return "\n\n".join(out)
    return ""


class OnsConnector(_JsonApi):
    """Office for National Statistics, via the beta API at ``api.beta.ons.gov.uk/v1``.

    Verified live during this build: ``/v1/search``, ``/v1/datasets``,
    ``/v1/datasets/<id>``, ``.../editions`` and ``.../versions`` all return 200.
    (The retired ``api.ons.gov.uk/dataset`` host answers 404 with a
    decommissioning notice; it is not used here.)

    Human-facing URLs are built from the website host, not the API host: a
    search hit's ``uri`` is a ``www.ons.gov.uk`` path, and a dataset's page is
    ``www.ons.gov.uk/datasets/<id>``, which redirects to the latest published
    version -- both open in a browser, which is what `Finding.url` promises.
    """

    source: Source = BY_KEY["ons"]

    def __init__(self, *, base_url: str = ONS_BASE, **kw: Any) -> None:
        super().__init__(**kw)
        self._base = base_url.rstrip("/")

    async def search(
        self,
        query: str,
        *,
        limit: int = 25,
        content_types: Sequence[str] | None = None,
        **_kw: Any,
    ) -> ConnectorResult:
        """Search the ONS site.

        `content_types` filters on ONS's own type vocabulary (``bulletin``,
        ``dataset_landing_page``, ``timeseries``, ``article``,
        ``static_methodology``, ...). ONS reads a repeated ``content_type``
        parameter, so several OR together.
        """
        started = time.monotonic()
        self._requests = 0
        if not (query or "").strip():
            return self._ok([], "empty query", started)
        url = f"{self._base}/search"
        params: list[tuple[str, Any]] = [("q", query), ("limit", str(max(0, limit)))]
        for ct in content_types or ():
            params.append(("content_type", ct))
        try:
            payload = await self._get_json(url, params=params)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)

        endpoint = str(httpx.URL(url, params=params))
        items = payload.get("items") if isinstance(payload, dict) else None
        rows = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        findings: list[Finding] = []
        for row in rows[: max(0, limit)]:
            uri = str(row.get("uri") or "")
            if not uri:
                continue
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=_ons_url(uri),
                    title=str(row.get("title") or uri),
                    published=str(row.get("release_date") or "") or None,
                    summary=str(row.get("summary") or row.get("meta_description") or ""),
                    fields={
                        "uri": uri,
                        "content_type": row.get("type"),
                        "edition": row.get("edition") or None,
                        "cdid": row.get("cdid") or None,
                        "dataset_id": row.get("dataset_id") or None,
                        "keywords": [k for k in (row.get("keywords") or []) if k],
                        "match": "ons_search",
                    },
                    raw_endpoint=endpoint,
                )
            )
        total = payload.get("count") if isinstance(payload, dict) else 0
        note = f"{len(findings)} of {total} ONS results" if findings else "no ONS results"
        return self._ok(findings, note, started)

    async def datasets(self, *, limit: int = 25, offset: int = 0, **_kw: Any) -> ConnectorResult:
        """List the ONS dataset catalogue (``/v1/datasets``).

        Note that this endpoint ignores a ``q`` parameter -- passing one returns
        the unfiltered catalogue, which looks like a successful search and is
        not. Use :meth:`search` for anything query-shaped.
        """
        started = time.monotonic()
        self._requests = 0
        url = f"{self._base}/datasets"
        params = [("limit", str(max(0, limit))), ("offset", str(max(0, offset)))]
        try:
            payload = await self._get_json(url, params=params)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)
        endpoint = str(httpx.URL(url, params=params))
        items = payload.get("items") if isinstance(payload, dict) else None
        rows = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        findings = [self._dataset_finding(r, endpoint) for r in rows]
        total = payload.get("total_count") if isinstance(payload, dict) else 0
        return self._ok(findings, f"{len(findings)} of {total} ONS datasets", started)

    async def dataset(self, dataset_id: str, **_kw: Any) -> ConnectorResult:
        """One dataset's metadata (``/v1/datasets/<id>``)."""
        started = time.monotonic()
        self._requests = 0
        ident = (dataset_id or "").strip().strip("/")
        if not ident:
            return self._fail(_Fetch("no ONS dataset id given"), started)
        url = f"{self._base}/datasets/{ident}"
        try:
            payload = await self._get_json(url)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)
        if not isinstance(payload, dict):
            return self._fail(
                _Fetch(f"unexpected payload type {type(payload).__name__} from {url}"), started
            )
        return self._ok([self._dataset_finding(payload, url, fallback_id=ident)], f"dataset {ident}", started)

    async def editions(self, dataset_id: str, **_kw: Any) -> ConnectorResult:
        """Editions of one dataset (``/v1/datasets/<id>/editions``)."""
        started = time.monotonic()
        self._requests = 0
        ident = (dataset_id or "").strip().strip("/")
        if not ident:
            return self._fail(_Fetch("no ONS dataset id given"), started)
        url = f"{self._base}/datasets/{ident}/editions"
        try:
            payload = await self._get_json(url)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)
        items = payload.get("items") if isinstance(payload, dict) else None
        rows = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        findings: list[Finding] = []
        for row in rows:
            edition = str(row.get("edition") or "")
            links = row.get("links") if isinstance(row.get("links"), dict) else {}
            latest = links.get("latest_version") if isinstance(links, dict) else None
            latest_id = str((latest or {}).get("id") or "") if isinstance(latest, dict) else ""
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=_ons_dataset_url(ident, edition=edition, version=latest_id),
                    title=f"{ident}: edition {edition or 'unknown'}",
                    summary=f"state={row.get('state')}; latest version={latest_id or 'n/a'}",
                    fields={
                        "dataset_id": ident,
                        "edition": edition,
                        "edition_uuid": row.get("id"),
                        "state": row.get("state"),
                        "latest_version": latest_id or None,
                        "match": "ons_editions",
                    },
                    raw_endpoint=url,
                )
            )
        return self._ok(findings, f"{len(findings)} editions of {ident}", started)

    async def versions(self, dataset_id: str, edition: str, **_kw: Any) -> ConnectorResult:
        """Versions of one dataset edition (``.../editions/<edition>/versions``).

        A version carries the downloadable distributions under ``downloads``
        (csv/xlsx hrefs) plus its ``dimensions``; both are kept in
        `Finding.fields` so a caller can go straight to the data file.
        """
        started = time.monotonic()
        self._requests = 0
        ident = (dataset_id or "").strip().strip("/")
        ed = (edition or "").strip().strip("/")
        if not ident or not ed:
            return self._fail(_Fetch("ONS versions needs both a dataset id and an edition"), started)
        url = f"{self._base}/datasets/{ident}/editions/{ed}/versions"
        try:
            payload = await self._get_json(url)
        except _Fetch as exc:
            return self._fail(exc, started)
        except Exception as exc:  # noqa: BLE001
            return self._fail(_Fetch(f"unexpected {type(exc).__name__}: {exc}"), started)
        items = payload.get("items") if isinstance(payload, dict) else None
        rows = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        findings: list[Finding] = []
        for row in rows:
            version = str(row.get("version") or "")
            downloads = row.get("downloads") if isinstance(row.get("downloads"), dict) else {}
            findings.append(
                Finding(
                    source_key=self.source.key,
                    authority=self.source.authority,
                    url=_ons_dataset_url(ident, edition=ed, version=version),
                    title=f"{ident} {ed} v{version or '?'}",
                    published=str(row.get("release_date") or "") or None,
                    summary=str(row.get("usage_notes") or "") if isinstance(row.get("usage_notes"), str) else "",
                    fields={
                        "dataset_id": ident,
                        "edition": ed,
                        "version": version,
                        "state": row.get("state"),
                        "release_date": row.get("release_date"),
                        "dimensions": [
                            {"id": d.get("id"), "name": d.get("name"), "label": d.get("label")}
                            for d in (row.get("dimensions") or [])
                            if isinstance(d, dict)
                        ],
                        "downloads": {
                            k: (v.get("href") if isinstance(v, dict) else v)
                            for k, v in (downloads or {}).items()
                        },
                        "alerts": row.get("alerts") or [],
                        "match": "ons_versions",
                    },
                    raw_endpoint=url,
                )
            )
        return self._ok(findings, f"{len(findings)} versions of {ident}/{ed}", started)

    def _dataset_finding(
        self, row: Mapping[str, Any], endpoint: str, *, fallback_id: str = ""
    ) -> Finding:
        ident = str(row.get("id") or fallback_id)
        links = row.get("links") if isinstance(row.get("links"), dict) else {}
        latest = links.get("latest_version") if isinstance(links, dict) else None
        latest_href = str((latest or {}).get("href") or "") if isinstance(latest, dict) else ""
        contacts = [c for c in (row.get("contacts") or []) if isinstance(c, dict)]
        return Finding(
            source_key=self.source.key,
            authority=self.source.authority,
            url=_ons_dataset_url(ident),
            title=str(row.get("title") or ident),
            published=str(row.get("last_updated") or "") or None,
            summary=str(row.get("description") or ""),
            fields={
                "dataset_id": ident,
                "keywords": [k for k in (row.get("keywords") or []) if k],
                "release_frequency": row.get("release_frequency"),
                "next_release": row.get("next_release"),
                "national_statistic": row.get("national_statistic"),
                "unit_of_measure": row.get("unit_of_measure"),
                "state": row.get("state"),
                "latest_version_api": latest_href or None,
                "contact": (contacts[0].get("email") if contacts else None),
                "qmi": (row.get("qmi") or {}).get("href") if isinstance(row.get("qmi"), dict) else None,
                "match": "ons_datasets",
            },
            raw_endpoint=endpoint,
        )


def _ons_url(uri: str) -> str:
    """Absolutise an ONS search ``uri`` (a www.ons.gov.uk site path)."""
    uri = (uri or "").strip()
    if not uri:
        return ""
    if uri.startswith(("http://", "https://")):
        return uri
    return ONS_SITE + ("" if uri.startswith("/") else "/") + uri


def _ons_dataset_url(dataset_id: str, *, edition: str = "", version: str = "") -> str:
    """Human-openable ONS dataset page.

    ``/datasets/<id>`` redirects to the latest published version, so it stays
    correct as new versions land; the fuller form is used when the edition and
    version are both known, which is a stable citation of exactly what was read.
    """
    if not dataset_id:
        return ONS_SITE
    if edition and version:
        return f"{ONS_SITE}/datasets/{dataset_id}/editions/{edition}/versions/{version}"
    return f"{ONS_SITE}/datasets/{dataset_id}"
