"""Tests for `.env` loading.

Two properties matter more than the parsing:

1. **The real environment wins.** A stale `.env` beating an explicit
   `KEY=... python -m crawler.cli` would not raise an error -- the request
   would succeed against the wrong account. That is the expensive bug.
2. **Values never escape.** `LoadResult`, `summary()` and every error message
   carry variable *names* only. The sentinel tests below are the guard.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from crawler import credentials as cred
from crawler.credentials import (
    EnvFileError,
    LoadResult,
    describe_env_file,
    ensure_env_loaded,
    find_env_file,
    load_env_file,
    parse_env_file,
    reset_env_loaded_for_tests,
)

SENTINEL = "SENTINEL-nyt-key-do-not-leak-7f3a9c"


@pytest.fixture(autouse=True)
def _forget_process_load():
    reset_env_loaded_for_tests()
    yield
    reset_env_loaded_for_tests()


# --- parsing ---------------------------------------------------------------

@pytest.mark.parametrize(
    "line, expected",
    [
        ("A=1", {"A": "1"}),
        ("export A=1", {"A": "1"}),
        ("  A  =  1  ", {"A": "1"}),
        ("A=", {"A": ""}),
        ("A==1", {"A": "=1"}),                      # only the first = splits
        ('A="  spaced  "', {"A": "  spaced  "}),    # quotes preserve space
        ("A='literal\\n'", {"A": "literal\\n"}),    # single quotes are literal
        ('A="esc\\n"', {"A": "esc\n"}),             # double quotes unescape
        ("A=key#hash", {"A": "key#hash"}),          # # with no space is data
        ("A=val   # note", {"A": "val"}),           # # after space is a comment
        ("A=$NOT_EXPANDED", {"A": "$NOT_EXPANDED"}),
        ("_A1=x", {"_A1": "x"}),
    ],
)
def test_parse_accepts_the_common_dotenv_subset(line, expected):
    assert parse_env_file(line) == expected


def test_parse_skips_comments_and_blanks_and_strips_bom():
    text = "﻿# header\n\n   \nA=1\n# trailing\n"
    assert parse_env_file(text) == {"A": "1"}


def test_parse_later_line_wins():
    assert parse_env_file("A=1\nA=2") == {"A": "2"}


@pytest.mark.parametrize("bad", ["no equals sign", "1BAD=x", "A-B=x", "A B=x", "=x"])
def test_parse_rejects_malformed_lines(bad):
    with pytest.raises(EnvFileError):
        parse_env_file(bad)


def test_parse_error_never_quotes_the_line_content():
    """A malformed credential line is still a credential."""
    with pytest.raises(EnvFileError) as exc:
        parse_env_file(f"NYT_API_KEY {SENTINEL}")   # missing '='
    assert SENTINEL not in str(exc.value)
    assert "line 1" in str(exc.value)


# --- precedence ------------------------------------------------------------

def test_real_environment_beats_the_file(tmp_path):
    (tmp_path / ".env").write_text("K=from-file\n")
    env = {"K": "from-real-env"}
    r = load_env_file(tmp_path / ".env", environ=env)
    assert env["K"] == "from-real-env"
    assert r.already_set == ("K",)
    assert r.applied == ()


def test_blank_in_real_environment_does_not_block_the_file(tmp_path):
    """`K=` exported by a shell profile is absence, not a value."""
    (tmp_path / ".env").write_text("K=from-file\n")
    env = {"K": "   "}
    load_env_file(tmp_path / ".env", environ=env)
    assert env["K"] == "from-file"


def test_override_inverts_precedence(tmp_path):
    (tmp_path / ".env").write_text("K=from-file\n")
    env = {"K": "from-real-env"}
    load_env_file(tmp_path / ".env", environ=env, override=True)
    assert env["K"] == "from-file"


def test_blank_value_is_not_applied(tmp_path):
    """An emptied line reads as disabled, so it must behave as disabled."""
    (tmp_path / ".env").write_text("K=\n")
    env: dict[str, str] = {}
    r = load_env_file(tmp_path / ".env", environ=env)
    assert env == {}
    assert r.empty == ("K",)


def test_missing_file_is_not_an_error():
    r = load_env_file(Path("/nonexistent/.env"), environ={})
    assert r.found is False
    assert r.applied == ()
    assert "no .env" in r.summary()


# --- discovery -------------------------------------------------------------

def test_find_walks_up_to_the_repo_root(tmp_path):
    (tmp_path / ".env").write_text("K=v\n")
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    assert find_env_file(deep) == tmp_path / ".env"


def test_find_returns_none_when_absent(tmp_path):
    assert find_env_file(tmp_path) is None


def test_find_stops_at_the_nearest_file(tmp_path):
    (tmp_path / ".env").write_text("K=outer\n")
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / ".env").write_text("K=inner\n")
    assert find_env_file(inner) == inner / ".env"


# --- permissions -----------------------------------------------------------

def test_warns_when_the_file_is_readable_beyond_its_owner(tmp_path):
    p = tmp_path / ".env"
    p.write_text("K=v\n")
    p.chmod(0o644)
    notes = describe_env_file(p)
    assert notes and "chmod 600" in notes[0]


def test_silent_when_the_file_is_owner_only(tmp_path):
    p = tmp_path / ".env"
    p.write_text("K=v\n")
    p.chmod(0o600)
    assert describe_env_file(p) == ()


# --- the leak guard --------------------------------------------------------

def test_no_credential_value_appears_in_the_result_or_its_summary(tmp_path):
    p = tmp_path / ".env"
    p.write_text(f"NYT_API_KEY={SENTINEL}\nCOMPANIES_HOUSE_KEY={SENTINEL}-2\n")
    p.chmod(0o644)                       # also exercise the warning path
    env: dict[str, str] = {}
    r = load_env_file(p, environ=env)

    assert env["NYT_API_KEY"] == SENTINEL, "the value must still reach the env"
    for blob in (repr(r), str(r), r.summary(), " ".join(r.warnings)):
        assert SENTINEL not in blob
    assert "NYT_API_KEY" in r.summary(), "names are safe and are the point"


# --- process-wide seeding --------------------------------------------------

def test_ensure_env_loaded_runs_at_most_once():
    first = ensure_env_loaded()
    assert ensure_env_loaded() is first


def test_ensure_env_loaded_survives_a_broken_file(monkeypatch, tmp_path):
    bad = tmp_path / ".env"
    bad.write_text("this is not a dotenv file\n")
    monkeypatch.setattr(cred, "find_env_file", lambda *a, **k: bad)
    r = ensure_env_loaded()
    assert r.warnings and "could not read .env" in r.warnings[0]


def test_present_keys_with_an_explicit_env_ignores_dotenv(monkeypatch):
    """Determinism: a `.env` on the dev's machine must not change test results."""
    from crawler.sources import present_keys

    def _boom(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("present_keys(env=...) consulted .env")

    monkeypatch.setattr(cred, "load_env_file", _boom)
    assert present_keys(env={}) == set()


def test_present_keys_sees_a_value_seeded_from_dotenv(monkeypatch, tmp_path):
    from crawler.sources import present_keys

    p = tmp_path / ".env"
    p.write_text(f"NYT_API_KEY={SENTINEL}\n")
    monkeypatch.setattr(cred, "find_env_file", lambda *a, **k: p)
    monkeypatch.delenv("NYT_API_KEY", raising=False)
    assert "NYT_API_KEY" in present_keys()
    assert os.environ["NYT_API_KEY"] == SENTINEL


def test_dotenv_reaches_the_connector_credential_helper(monkeypatch, tmp_path):
    from crawler.connectors.base import credential
    from crawler.sources import REGISTRY

    nyt = next(s for s in REGISTRY if s.key == "nyt")
    p = tmp_path / ".env"
    p.write_text(f"NYT_API_KEY={SENTINEL}\n")
    monkeypatch.setattr(cred, "find_env_file", lambda *a, **k: p)
    monkeypatch.delenv("NYT_API_KEY", raising=False)
    assert credential(nyt) == SENTINEL
