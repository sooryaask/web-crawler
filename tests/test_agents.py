"""Tier 2 / Tier 3 subagent plumbing.

Deterministic: the `claude` CLI is replaced by a stub script, so these tests
assert the CONTRACT around the agent -- prompt contents, verdict parsing,
gating semantics, and failure degradation -- without a model call. The
live-agent path is verified separately by `scripts/tier2_injection_check.py`.

The most important case here is the last one: a crawl that finished must keep
its data even when the reviewer cannot run.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from crawler import agents
from crawler.agents import AgentVerdict, _parse_verdict, run_repair_agent, run_validation_agent
from crawler.contracts import Record
from crawler.validate import PRODUCT_SPEC, ValidationReport


def _stub(tmp_path: Path, *, stdout: str = "", code: int = 0, name: str = "claude") -> Path:
    """Write a fake `claude` that echoes fixed output, and record its argv."""
    p = tmp_path / name
    p.write_text(
        "#!/bin/sh\n"
        f'printf %s "$*" > "{tmp_path}/argv.txt"\n'
        f'cat <<"STUBEOF"\n{stdout}\nSTUBEOF\n'
        f"exit {code}\n"
    )
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _report(tmp_path: Path) -> Path:
    """A run dir with one clean and three deliberately broken records."""
    rep = ValidationReport(PRODUCT_SPEC, repair_min_pages=2)
    rep.add(Record(
        url="https://shop.test/p/good-widget",
        host="shop.test",
        fields={"headline": "A Perfectly Good Widget",
                "body": "x" * 400, "price": "GBP 12.00",
                "description": "A genuinely descriptive sentence about it.",
                "canonical": "https://shop.test/p/good-widget",
                "image": "https://shop.test/i.png"},
        template="product",
    ))
    # 1. cookie banner where the headline should be
    rep.add(Record(url="https://shop.test/p/a", host="shop.test",
                   fields={"headline": "Accept all cookies", "body": "y" * 400},
                   template="product"))
    # 2. markup leaked into a text field
    rep.add(Record(url="https://shop.test/p/b", host="shop.test",
                   fields={"headline": "<div class='t'>Widget</div>", "body": "z" * 400},
                   template="product"))
    # 3. mojibake from a mis-decode
    rep.add(Record(url="https://shop.test/p/c", host="shop.test",
                   fields={"headline": "CafÃ© Widget Deluxe", "body": "w" * 400},
                   template="product"))
    rep.write(tmp_path)
    return tmp_path


# -- verdict parsing -----------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("VERDICT: PASS", "PASS"),
    ("# H\n\nVERDICT: FAIL\n\nbody", "FAIL"),
    ("**VERDICT:** WARN", "WARN"),
    ("  verdict:   pass  ", "PASS"),
    ("VERDICT: PASS (with caveats)", "PASS"),
    ("no verdict anywhere", "ERROR"),
    ("", "ERROR"),
])
def test_parse_verdict(text, want):
    assert _parse_verdict(text) == want


def test_unparseable_review_is_error_not_pass():
    """Silently passing an unreadable review would defeat the whole gate."""
    assert _parse_verdict("The crawl looked fine to me!") == "ERROR"


# -- gating --------------------------------------------------------------

def test_only_fail_gates():
    assert AgentVerdict("FAIL", "").gating_failure is True
    for s in ("PASS", "WARN", "SKIPPED", "ERROR"):
        assert AgentVerdict(s, "").gating_failure is False, s


def test_error_does_not_gate_because_it_is_infrastructure():
    """A reviewer that could not run is an infra problem, not a data problem.
    Gating on it would block pipelines whenever the CLI hiccups."""
    assert AgentVerdict("ERROR", "agent timed out").gating_failure is False


# -- Tier 2 --------------------------------------------------------------

def test_tier2_sends_flagged_and_clean_records_and_parses_verdict(tmp_path, monkeypatch):
    run = _report(tmp_path / "run")
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(
        tmp_path, stdout="# Crawl Validation Verdict\n\nVERDICT: FAIL\n\nfound three.")))

    v = run_validation_agent(run, spec_fields=[f.name for f in PRODUCT_SPEC])

    assert v.status == "FAIL"
    assert v.gating_failure is True
    assert (run / "verdict.md").exists()
    assert "found three" in (run / "verdict.md").read_text()

    # The prompt must carry the evidence the reviewer needs.
    prompt = (run / "agent_task.md").read_text()
    for needle in ("Accept all cookies", "shop.test/p/b", "good-widget",
                   "boilerplate:headline", "mojibake:headline"):
        assert needle in prompt, f"prompt is missing {needle!r}"


def test_tier2_prompt_includes_all_three_injected_defects(tmp_path, monkeypatch):
    """Plan check: three known-bad records injected into an otherwise clean run
    must all reach the reviewer. This tests the VALIDATOR, not the crawler."""
    run = _report(tmp_path / "run")
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(tmp_path, stdout="VERDICT: FAIL")))
    run_validation_agent(run, spec_fields=[f.name for f in PRODUCT_SPEC])

    data = json.loads((run / "validation.json").read_text())
    flagged = {r["url"]: r["flags"] for r in data["flagged_records"]}
    assert len(flagged) == 3, f"expected 3 flagged, got {list(flagged)}"
    assert any("boilerplate" in f for f in flagged["https://shop.test/p/a"])
    assert any("html_tag_leak" in f for f in flagged["https://shop.test/p/b"])
    assert any("mojibake" in f for f in flagged["https://shop.test/p/c"])
    # and the clean record must NOT be flagged
    assert "https://shop.test/p/good-widget" not in flagged


def test_tier2_missing_report_is_an_error(tmp_path):
    v = run_validation_agent(tmp_path / "nonexistent")
    assert v.status == "ERROR"


# -- degradation ---------------------------------------------------------

def test_tier2_degrades_when_cli_absent(tmp_path, monkeypatch):
    """A finished crawl keeps its data even with no reviewer available."""
    run = _report(tmp_path / "run")
    monkeypatch.setattr(agents, "CLAUDE_BIN", None)

    v = run_validation_agent(run)
    assert v.status == "SKIPPED"
    assert v.gating_failure is False
    text = (run / "verdict.md").read_text()
    assert "SKIPPED" in text
    assert "agent_task.md" in text, "must tell the operator how to run it by hand"
    assert (run / "validation.json").exists(), "crawl data must survive"


def test_tier2_degrades_when_cli_fails(tmp_path, monkeypatch):
    run = _report(tmp_path / "run")
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(tmp_path, stdout="boom", code=3)))
    v = run_validation_agent(run)
    assert v.status == "SKIPPED"
    assert (run / "validation.json").exists()


def test_tier2_degrades_on_empty_output(tmp_path, monkeypatch):
    run = _report(tmp_path / "run")
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(tmp_path, stdout="")))
    v = run_validation_agent(run)
    assert v.status == "SKIPPED"


# -- Tier 3 --------------------------------------------------------------

def test_tier3_writes_a_proposal_and_never_hot_patches(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(
        tmp_path, stdout="# Selector Repair: shop.test\n\n## Proposed selectors\n| a | b | c | d |")))
    run = tmp_path / "run"
    v = run_repair_agent(
        run, "shop.test",
        reason="25 consecutive failures; headline null_rate 1.0",
        html_samples=["<html><h2 class='new-title'>Hi</h2></html>"],
        current_config={"spec_fields": ["headline"], "extractor": "HtmlExtractor"},
    )
    assert v.path is not None and v.path.exists()
    assert "Proposed selectors" in v.path.read_text()

    prompt = (run / "repair-shop.test.task.md").read_text()
    assert "new-title" in prompt, "the new markup must reach the agent"
    assert "25 consecutive failures" in prompt
    assert "PROPOSALS for human review" in prompt


def test_tier3_host_with_port_makes_a_safe_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "CLAUDE_BIN", str(_stub(tmp_path, stdout="ok")))
    v = run_repair_agent(tmp_path / "run", "127.0.0.1:8080", reason="x",
                         html_samples=["<html/>"], current_config={})
    assert v.path is not None and ":" not in v.path.name


def test_tier3_degrades_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "CLAUDE_BIN", None)
    v = run_repair_agent(tmp_path / "run", "shop.test", reason="x",
                         html_samples=["<html/>"], current_config={})
    assert v.status == "SKIPPED"
    assert v.path is not None and v.path.exists()
