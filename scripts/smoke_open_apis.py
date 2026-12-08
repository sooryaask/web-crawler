#!/usr/bin/env python
"""Live smoke test for the OPEN-API connectors: SEC EDGAR, GOV.UK, ONS.

This is the ONLY thing in the repo that touches the network. The pytest suites
for these connectors are entirely fixture-driven; this script exists to catch
the failure those cannot -- the live API changing shape underneath us.

    .venv/bin/python scripts/smoke_open_apis.py            # everything
    .venv/bin/python scripts/smoke_open_apis.py sec ons     # pick sections

Deliberately NOT named test_*.py, so pytest never collects it (and `testpaths`
in pytest.ini keeps collection inside tests/ anyway). It makes roughly 15
requests in total, inside SEC's published 10 req/s limit.

Set CRAWLER_CONTACT to an address you are happy to publish before running it:
SEC's fair-access policy asks for a contactable User-Agent, and this script
sends whatever crawler.contracts.USER_AGENT resolves to.
"""

from __future__ import annotations

import asyncio
import os
import sys

# Importable when run straight from the repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys as _sys
from pathlib import Path as _Path

# Running `python scripts/foo.py` puts `scripts/` on sys.path, not the repo
# root, so `import crawler` fails. The repo is deliberately not pip-installed
# (no packaging step for a project you clone and run), so each script puts the
# root on the path itself. Without this, every command in the README is wrong.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from crawler.connectors.base import Connector, ConnectorResult  # noqa: E402
from crawler.connectors.govuk import GovUkConnector, OnsConnector  # noqa: E402
from crawler.connectors.sec import SecConnector  # noqa: E402
from crawler.contracts import USER_AGENT  # noqa: E402

RULE = "=" * 78
FAILURES: list[str] = []


def show(label: str, res: ConnectorResult, *, sample: int = 3) -> None:
    status = "ok" if res.ok else "FAIL"
    print(f"\n-- {label}")
    print(
        f"   {status}  findings={res.count}  requests={res.requests_made}  "
        f"{res.elapsed_s:.2f}s"
    )
    print(f"   reason: {res.reason or '(none)'}")
    if not res.ok:
        FAILURES.append(f"{label}: {res.reason}")
    for f in res.findings[:sample]:
        print(f"   * {f.title[:96]}")
        print(f"     {f.url}")
        if f.published:
            print(f"     published: {f.published}")
        interesting = {
            k: v
            for k, v in f.fields.items()
            if k in {"form", "value", "unit", "period_end", "document_type",
                     "content_type", "dataset_id", "version", "accession"}
            and v not in (None, "", [])
        }
        if interesting:
            print(f"     {interesting}")
    if res.ok and not res.findings:
        print("   (no findings -- a valid answer, not an error)")


async def smoke_sec() -> None:
    print(f"\n{RULE}\nSEC EDGAR  (data.sec.gov / efts.sec.gov / www.sec.gov)\n{RULE}")
    c = SecConnector()
    try:
        print(f"   protocol check: isinstance(conn, Connector) = {isinstance(c, Connector)}")
        show("company('AAPL', forms=['10-K','10-Q'])",
             await c.company("AAPL", forms=["10-K", "10-Q"], limit=3))
        show("company('Apple')  [title-substring resolution]",
             await c.company("Apple", limit=2), sample=2)
        show("financials('MSFT')  [XBRL companyconcept]",
             await c.financials(
                 "MSFT",
                 concepts=("RevenueFromContractWithCustomerExcludingAssessedTax",
                           "NetIncomeLoss"),
                 per_concept=2,
             ))
        show("search('\"supply chain resilience\"', forms=10-K/10-Q)",
             await c.search('"supply chain resilience"', forms=("10-K", "10-Q"), limit=3))
        show("company('No Such Company Plc')  [expected ok=False]",
             await c.company("No Such Company Plc 12345"))
        # The one above is a deliberate failure; do not count it.
        if FAILURES and FAILURES[-1].startswith("company('No Such"):
            FAILURES.pop()
            print("   ^ expected failure, not counted")

        # Prove the permalink actually resolves, which no offline test can.
        res = await c.company("AAPL", forms=["10-K"], limit=1)
        if res.ok and res.findings:
            url = res.findings[0].url
            resp = await c._client.get(url)
            print(f"\n-- permalink HEAD-check\n   GET {url}\n   -> HTTP {resp.status_code}, "
                  f"{len(resp.content)} bytes, {resp.headers.get('content-type')}")
            if resp.status_code != 200:
                FAILURES.append(f"permalink did not resolve: {url} -> {resp.status_code}")
    finally:
        await c.aclose()


async def smoke_govuk() -> None:
    print(f"\n{RULE}\nGOV.UK  (www.gov.uk/api)\n{RULE}")
    c = GovUkConnector()
    try:
        print(f"   protocol check: isinstance(conn, Connector) = {isinstance(c, Connector)}")
        show("search('inflation')", await c.search("inflation", limit=3))
        show("search('inflation', document_types=[national_statistics, official_statistics], "
             "order=-public_timestamp)",
             await c.search(
                 "inflation",
                 limit=3,
                 document_types=("national_statistics", "official_statistics"),
                 order="-public_timestamp",
             ))
        show("search(..., document_types=['no_such_document_type_xyzzy'])  [expect 0, ok=True]",
             await c.search("inflation", document_types=("no_such_document_type_xyzzy",)))
        show("content('vat-rates')", await c.content("vat-rates"))
        show("content('no-such-page-xyzzy')  [expected ok=False]",
             await c.content("no-such-page-xyzzy"))
        if FAILURES and FAILURES[-1].startswith("content('no-such"):
            FAILURES.pop()
            print("   ^ expected failure, not counted")
    finally:
        await c.aclose()


async def smoke_ons() -> None:
    print(f"\n{RULE}\nONS  (api.beta.ons.gov.uk/v1)\n{RULE}")
    c = OnsConnector()
    try:
        print(f"   protocol check: isinstance(conn, Connector) = {isinstance(c, Connector)}")
        print(f"   base_url: {c._base}")
        show("search('consumer price inflation', content_types=['bulletin'])",
             await c.search("consumer price inflation", limit=3, content_types=("bulletin",)))
        cat = await c.datasets(limit=3)
        show("datasets(limit=3)", cat)
        ident = ""
        if cat.ok and cat.findings:
            ident = str(cat.findings[0].fields.get("dataset_id") or "")
        if ident:
            show(f"dataset({ident!r})", await c.dataset(ident))
            eds = await c.editions(ident)
            show(f"editions({ident!r})", eds)
            if eds.ok and eds.findings:
                edition = str(eds.findings[0].fields.get("edition") or "")
                if edition:
                    show(f"versions({ident!r}, {edition!r})", await c.versions(ident, edition))
        show("dataset('not-a-real-dataset-xyz')  [expected ok=False]",
             await c.dataset("not-a-real-dataset-xyz"))
        if FAILURES and FAILURES[-1].startswith("dataset('not-a-real"):
            FAILURES.pop()
            print("   ^ expected failure, not counted")
    finally:
        await c.aclose()


async def main(which: set[str]) -> int:
    print(RULE)
    print("LIVE smoke test -- crawler/connectors/{sec,govuk}.py")
    print(f"User-Agent sent: {USER_AGENT}")
    if not os.environ.get("CRAWLER_CONTACT", "").strip():
        print("NOTE: CRAWLER_CONTACT is unset. SEC's fair-access policy asks for a")
        print("      contactable address in the User-Agent; set it before any real run.")
    print(RULE)

    if "sec" in which:
        await smoke_sec()
    if "govuk" in which:
        await smoke_govuk()
    if "ons" in which:
        await smoke_ons()

    print(f"\n{RULE}")
    if FAILURES:
        print(f"SMOKE FAILED -- {len(FAILURES)} unexpected failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        print(RULE)
        return 1
    print("SMOKE OK -- every live call behaved as the connectors expect.")
    print(RULE)
    return 0


if __name__ == "__main__":
    picked = {a.lower() for a in sys.argv[1:]} or {"sec", "govuk", "ons"}
    unknown = picked - {"sec", "govuk", "ons"}
    if unknown:
        print(f"unknown section(s): {', '.join(sorted(unknown))}; "
              f"choose from sec, govuk, ons")
        raise SystemExit(2)
    raise SystemExit(asyncio.run(main(picked)))
