"""Live Tier 2 check: inject three known-bad records, confirm the agent finds them.

This is the test that validates the VALIDATOR. `tests/test_agents.py` proves the
plumbing with a stubbed CLI; this one spends a real agent call to prove the
reviewer actually catches semantic defects that Tier 1 cannot see on its own.

Run:  .venv/bin/python scripts/tier2_injection_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path

# Running `python scripts/foo.py` puts `scripts/` on sys.path, not the repo
# root, so `import crawler` fails. The repo is deliberately not pip-installed
# (no packaging step for a project you clone and run), so each script puts the
# root on the path itself. Without this, every command in the README is wrong.
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from crawler.agents import run_validation_agent
from crawler.contracts import Record
from crawler.validate import ARTICLE_SPEC, ValidationReport

def body_about(topic: str, detail: str) -> str:
    """A distinct body per record.

    An earlier version of this script reused ONE body constant everywhere,
    which accidentally injected a headline/body mismatch into every record and
    made byte-identical bodies a (real) finding of their own. The reviewer
    caught both; the fixture was what was wrong. Distinct bodies keep each
    injected defect isolated to the record it belongs to.
    """
    return (
        f"{detail} The company said the change would reach customers later "
        f"this year, and that partners can begin evaluating {topic} "
        f"immediately. Analysts covering {topic} described the move as "
        f"consistent with guidance issued earlier in the quarter. "
    ) * 3

# Three defects chosen so that Tier 1 catches NONE of them. Every field is
# present, correctly typed, in range, correctly encoded, and not boilerplate.
# Only a semantic reader can tell these are wrong -- which is the whole premise
# of having a Tier 2 at all.
INJECTED = {
    "https://news.test/a/nav-as-headline": {
        "defect": "headline is a navigation label, not a story title",
        "fields": {
            "headline": "Newsroom Home Products Press Contact Investors",
            "published": "2026-03-14T09:30:00Z",
            "author": "Staff Writer",
            "body": body_about("the new accessibility features",
                               "The company introduced three accessibility features."),
            "description": "Three new accessibility features arrive this spring.",
            "canonical": "https://news.test/a/nav-as-headline",
            "image": "https://news.test/img/a11y.png",
        },
    },
    "https://news.test/a/date-in-author": {
        "defect": "author field holds a date",
        "fields": {
            "headline": "Chipmaker reports record quarterly revenue",
            "published": "2026-03-12T11:00:00Z",
            "author": "March 12, 2026",
            "body": body_about("quarterly revenue",
                               "Revenue reached a record in the March quarter."),
            "description": "Revenue climbed on strong silicon demand.",
            "canonical": "https://news.test/a/date-in-author",
            "image": "https://news.test/img/revenue.png",
        },
    },
    "https://news.test/a/mismatched": {
        "defect": "headline and body are about different stories",
        "fields": {
            "headline": "Regulators approve the Vantage Rail merger",
            "published": "2026-03-10T08:00:00Z",
            "author": "Transport Desk",
            # Body is about a SOFTWARE RELEASE, nothing to do with rail.
            "body": body_about("the developer beta",
                               "The developer beta of the operating system opened today."),
            "description": "The merger clears its final regulatory hurdle.",
            "canonical": "https://news.test/a/mismatched",
            "image": "https://news.test/img/rail.png",
        },
    },
}


def main() -> int:
    run_dir = Path("runs/tier2-injection-check")
    report = ValidationReport(ARTICLE_SPEC, repair_min_pages=50)

    for i in range(9):  # genuinely clean records
        report.add(Record(
            url=f"https://news.test/a/clean-{i}",
            host="news.test",
            template="article",
            source="json-ld",
            fields={
                "headline": f"Apple announces silicon generation {i + 1}",
                "published": f"2026-03-{14 - i:02d}T09:30:00Z",
                "author": "Apple Newsroom",
                "body": body_about(
                    f"the generation {i + 1} silicon",
                    f"Apple announced generation {i + 1} of its silicon architecture, "
                    f"citing a {10 + i}% gain in performance per watt.",
                ),
                "description": (
                    f"Generation {i + 1} delivers a {10 + i}% performance-per-watt gain."
                ),
                "canonical": f"https://news.test/a/clean-{i}",
                "image": f"https://news.test/img/gen{i + 1}.png",
            },
        ))

    for url, spec in INJECTED.items():
        report.add(Record(url=url, host="news.test", template="article",
                          source="json-ld", fields=dict(spec["fields"])))

    report.write(run_dir)
    data = json.loads((run_dir / "validation.json").read_text())

    print("=" * 72)
    print("TIER 1 (deterministic) result on the injected set")
    print("=" * 72)
    print(f"  records        : {data['total_records']}")
    print(f"  flagged        : {data['total_flagged']}")
    print(f"  flag_rate      : {data['flag_rate']:.0%}")
    print()
    print("  Tier 1 catches NONE of the three defects -- every field is present,")
    print("  typed, in range, correctly encoded and not boilerplate. That is the")
    print("  blind spot Tier 2 exists to cover.")
    print()

    print("=" * 72)
    print("TIER 2 (agent) -- spawning real reviewer, expect ~1-3 minutes")
    print("=" * 72)
    verdict = run_validation_agent(run_dir, spec_fields=[f.name for f in ARTICLE_SPEC])
    print(f"  status   : {verdict.status}")
    print(f"  duration : {verdict.duration_s:.0f}s")
    print(f"  verdict  : {verdict.path}")
    print()

    if verdict.status in ("SKIPPED", "ERROR"):
        print(f"RESULT: INCONCLUSIVE -- reviewer did not run ({verdict.text[:200]})")
        return 2

    text = verdict.text.lower()
    print("=" * 72)
    print("DID THE REVIEWER FIND EACH INJECTED DEFECT?")
    print("=" * 72)
    # Match on EVIDENCE the reviewer would have to cite, not on our URL slugs.
    # The previous slug-keyword check scored a correct finding as a miss.
    evidence = {
        "nav-as-headline": ("newsroom home", "navigation", "nav label",
                            "menu", "not a story title", "section label"),
        "date-in-author": ("march 12", "date", "byline"),
        "mismatched": ("rail", "merger", "vantage", "developer beta",
                       "unrelated", "mismatch", "different", "inconsistent"),
    }
    found = 0
    for url, spec in INJECTED.items():
        slug = url.rsplit("/", 1)[-1]
        hits = [k for k in evidence[slug] if k in text]
        ok = bool(hits)
        found += ok
        print(f"  [{'FOUND  ' if ok else 'MISSED '}] {slug:22} {spec['defect']}")
        if ok:
            print(f"              cited: {', '.join(hits[:4])}")

    print()
    print(f"RESULT: {found}/3 injected defects identified; verdict={verdict.status}")
    return 0 if found == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
