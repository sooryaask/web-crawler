"""Runtime subagent invocation -- Tier 2 validation and Tier 3 repair.

The crawler is a plain Python process, so it spawns subagents by shelling out
to the `claude` CLI in non-interactive mode (`claude -p`). Two deliberate
choices in how that is done:

* **The payload is inlined into the prompt, and no tools are granted.** The
  agent is being asked for a judgement, not to go exploring. Inlining keeps
  the run fully non-interactive (no permission prompts to block a crawl) and
  makes the agent's input reproducible -- you can read the exact prompt back
  out of the run directory afterwards.

* **Failure to reach an agent is never fatal.** A crawl that finished is worth
  keeping even if the reviewer could not run. Every entry point degrades to
  writing `agent_task.md` and returning a SKIPPED verdict, so the data is
  still on disk and the review can be run by hand later.

Tier 2 runs once per crawl RUN. Tier 3 runs only on a sustained extraction
collapse. Neither ever runs per page: crawls move at 10-100 pages/sec while an
agent call takes seconds, so a per-page agent would slow the crawler by orders
of magnitude to re-examine near-identical pages. Tier 1 (validate.py) is what
covers every record.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CLAUDE_BIN = os.environ.get("CRAWLER_CLAUDE_BIN") or shutil.which("claude")

VERDICTS = ("PASS", "WARN", "FAIL", "SKIPPED", "ERROR")


@dataclass(slots=True)
class AgentVerdict:
    status: str  # one of VERDICTS
    text: str
    path: Path | None = None
    duration_s: float = 0.0

    @property
    def gating_failure(self) -> bool:
        """True when a CI pipeline should stop. ERROR is not a gate -- a broken
        reviewer is an infrastructure problem, not an extraction problem."""
        return self.status == "FAIL"


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------

_TIER2_PROMPT = """You are reviewing the output of a web crawl for EXTRACTION ERRORS.

Deterministic checks have already run over every record (schema, required
fields, encoding/mojibake, HTML-tag leakage, length bounds, date parsing,
known-boilerplate strings). Do NOT repeat that work. Your job is the part
those checks structurally cannot do: decide whether each field actually
contains THE THING IT CLAIMS TO CONTAIN.

Look specifically for:
  * a field that is well-formed but semantically wrong -- cookie-banner or
    navigation text sitting in `headline`, a date in `author`, a photo caption
    as `body`
  * `body` that is really a teaser or truncated at a paywall boundary
  * `headline` carrying a site-name suffix, section label, or share prompt
  * fields that are plausible individually but inconsistent with each other
    (headline about one story, body about another)
  * a whole host or template whose extraction has silently degraded -- compare
    `null_rates` and `sources` across hosts in the report

You are given: the Tier 1 aggregate report, EVERY flagged record (up to a
cap), and a stratified sample of records Tier 1 considered CLEAN. Scrutinise
the clean sample hardest -- a flagged record is already known-bad, so the
valuable finding is a record that passed every mechanical check and is still
wrong.

Respond in GitHub-flavoured Markdown, in exactly this shape:

# Crawl Validation Verdict

VERDICT: <PASS|WARN|FAIL>

(Use PASS only if extraction is sound. WARN for real but non-blocking issues.
FAIL if a required field is systematically wrong for a host or template.)

## Summary
<2-4 sentences.>

## Per-host findings
| Host | Pages | Verdict | Issue |
|---|---|---|---|

## Concrete fixes
<For each real issue: the field, the probable cause, and the specific selector
or parser change that would fix it. Skip this section if PASS.>

## False positives in Tier 1
<Any flag you judge to be wrong, with the reason. This is how the
deterministic layer gets tuned, so be specific.>

Be concise and concrete. Do not invent problems to look thorough: if the
extraction is genuinely sound, say PASS and keep it short.

=== EXTRACTION SPEC (what each field is supposed to hold) ===
{spec}

=== TIER 1 REPORT ===
{report}
"""

_TIER3_PROMPT = """You are repairing BROKEN EXTRACTION SELECTORS for a web crawler.

Extraction for host `{host}` has collapsed: {reason}. This almost always means
the site changed its markup. Your job is to work out the NEW structure and
propose updated selectors.

You are given the current (failing) extraction config and a sample of raw HTML
from pages that failed.

Respond in GitHub-flavoured Markdown:

# Selector Repair: {host}

## Diagnosis
<What changed in the markup, and why the old selectors stopped matching.>

## Proposed selectors
| Field | Old | New | Confidence |
|---|---|---|---|

## Preferred strategy
<State whether this host is better served by JSON-LD, an embedded JSON blob
(`__NEXT_DATA__` / `__INITIAL_STATE__`), a JSON API endpoint, or CSS
selectors. If structured data is present in the HTML, say so -- it is far more
stable than CSS selectors and should be preferred.>

## Caveats
<Anything you are unsure about, and what it would take to confirm.>

These are PROPOSALS for human review; they are not applied automatically.

=== CURRENT (FAILING) CONFIG ===
{config}

=== RAW HTML SAMPLE ===
{html}
"""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


# --------------------------------------------------------------------------
# Invocation
# --------------------------------------------------------------------------


def _invoke(prompt: str, *, timeout: int, model: str | None) -> tuple[bool, str]:
    """Run `claude -p` with no tools. Returns (ok, stdout_or_error)."""
    if not CLAUDE_BIN:
        return False, "claude CLI not found on PATH"

    cmd = [CLAUDE_BIN, "-p", prompt, "--output-format", "text"]
    if model:
        cmd += ["--model", model]
    # No tools: this is a judgement task, and granting none keeps the call
    # non-interactive so it can never block a crawl on a permission prompt.
    cmd += ["--allowedTools", ""]

    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            # Run detached from the crawl's cwd expectations; the prompt is
            # self-contained so the working directory does not matter.
        )
    except subprocess.TimeoutExpired:
        return False, f"agent timed out after {timeout}s"
    except OSError as exc:
        return False, f"failed to launch agent: {exc}"

    if proc.returncode != 0:
        return False, f"agent exited {proc.returncode}: {proc.stderr.strip()[:2000]}"
    out = proc.stdout.strip()
    if not out:
        return False, "agent produced no output"
    return True, out


def _parse_verdict(text: str) -> str:
    for line in text.splitlines():
        s = line.strip().lstrip("*# ").strip()
        if s.upper().startswith("VERDICT:"):
            word = s.split(":", 1)[1].strip().strip("*`_ ").upper()
            for v in ("PASS", "WARN", "FAIL"):
                if word.startswith(v):
                    return v
    # No explicit verdict line: do not guess PASS. An unparseable review is an
    # infrastructure problem, and silently passing would defeat the point.
    return "ERROR"


# --------------------------------------------------------------------------
# Tier 2 -- once per crawl run
# --------------------------------------------------------------------------


def run_validation_agent(
    run_dir: Path,
    *,
    spec_fields: list[str] | None = None,
    model: str | None = None,
    timeout: int = 600,
    max_report_chars: int = 60_000,
) -> AgentVerdict:
    """Review a finished crawl's extracted data. Writes `verdict.md`."""
    run_dir = Path(run_dir)
    report_path = run_dir / "validation.json"
    if not report_path.exists():
        return AgentVerdict("ERROR", f"no validation.json in {run_dir}")

    report = _truncate(report_path.read_text(), max_report_chars)
    spec = json.dumps(spec_fields or [], indent=2)
    prompt = _TIER2_PROMPT.format(spec=spec, report=report)

    (run_dir / "agent_task.md").write_text(prompt)

    started = datetime.now(timezone.utc)
    ok, out = _invoke(prompt, timeout=timeout, model=model)
    duration = (datetime.now(timezone.utc) - started).total_seconds()

    verdict_path = run_dir / "verdict.md"
    if not ok:
        body = (
            f"# Crawl Validation Verdict\n\nVERDICT: SKIPPED\n\n"
            f"The Tier 2 review could not run: {out}\n\n"
            f"The crawl itself is unaffected and its data is intact. The exact "
            f"prompt was written to `agent_task.md`; run it by hand with:\n\n"
            f"```\nclaude -p \"$(cat {verdict_path.parent / 'agent_task.md'})\"\n```\n"
        )
        verdict_path.write_text(body)
        return AgentVerdict("SKIPPED", out, verdict_path, duration)

    verdict_path.write_text(out)
    return AgentVerdict(_parse_verdict(out), out, verdict_path, duration)


# --------------------------------------------------------------------------
# Tier 3 -- only on a sustained extraction collapse
# --------------------------------------------------------------------------


def run_repair_agent(
    run_dir: Path,
    host: str,
    *,
    reason: str,
    html_samples: list[str],
    current_config: dict[str, Any],
    model: str | None = None,
    timeout: int = 600,
    max_html_chars: int = 40_000,
) -> AgentVerdict:
    """Propose new selectors for a host whose extraction collapsed.

    Proposes only -- never hot-patches. An agent rewriting live extraction
    rules mid-crawl with nobody looking is how you get a database full of
    confidently-wrong data.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    joined = "\n\n<!-- ===== next sample ===== -->\n\n".join(html_samples[:3])
    prompt = _TIER3_PROMPT.format(
        host=host,
        reason=reason,
        config=json.dumps(current_config, indent=2, default=str),
        html=_truncate(joined, max_html_chars),
    )

    safe = host.replace(":", "_").replace("/", "_")
    (run_dir / f"repair-{safe}.task.md").write_text(prompt)

    started = datetime.now(timezone.utc)
    ok, out = _invoke(prompt, timeout=timeout, model=model)
    duration = (datetime.now(timezone.utc) - started).total_seconds()

    path = run_dir / f"repair-{safe}.md"
    if not ok:
        path.write_text(
            f"# Selector Repair: {host}\n\nVERDICT: SKIPPED\n\n"
            f"Repair agent could not run: {out}\n\nReason for trigger: {reason}\n"
        )
        return AgentVerdict("SKIPPED", out, path, duration)

    path.write_text(out)
    return AgentVerdict("WARN", out, path, duration)
