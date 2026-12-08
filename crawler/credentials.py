"""Credential loading for keyed sources.

Keys never live in source and never live in the registry. They reach the
process in exactly one of two ways:

1. the real process environment, or
2. a ``.env`` file in the repo root, which this module reads into the
   environment on request.

``.env`` is gitignored. It is the only file in the tree that is expected to
hold secrets, and nothing here will ever write a credential *value* to stdout,
to a log, to an exception message or into a ``repr``. :class:`LoadResult`
carries variable *names* only -- that asymmetry is deliberate and is what makes
it safe to print the result of a load.

Precedence
----------
The real environment wins. A variable already set to a non-empty value is not
overwritten by ``.env``, because an operator who types::

    NYT_API_KEY=live-key python -m crawler.cli ...

means it, and a stale ``.env`` silently beating that would be the worst kind of
bug to debug -- the request succeeds, against the wrong account. CI injecting
secrets as real environment variables gets the same guarantee for free.

``override=True`` inverts this, and exists only for tests.

Why not python-dotenv
---------------------
It is a good library. This is ~80 lines of parsing against a file format with
no formal spec, the project has a hard rule that credentials stay out of
dependency surface area, and vendoring the parse means the precedence rule
above is *ours* and is tested. The format accepted here is the common subset:
``KEY=value``, optional ``export`` prefix, ``#`` comments, single or double
quoting.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, MutableMapping

__all__ = [
    "ensure_env_loaded",
    "reset_env_loaded_for_tests",
    "DEFAULT_ENV_FILENAME",
    "LoadResult",
    "EnvFileError",
    "parse_env_file",
    "find_env_file",
    "load_env_file",
    "describe_env_file",
]

DEFAULT_ENV_FILENAME: Final[str] = ".env"

# POSIX-ish variable names. Anything else is a typo or an attempt to smuggle
# shell syntax through, and both deserve a loud failure rather than a guess.
_NAME_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")

# An unquoted value ends at a `#` that follows whitespace. A `#` with no
# leading space is kept, because it is legal inside a key.
_INLINE_COMMENT_RE: Final[re.Pattern[str]] = re.compile(r"\s+#.*\Z")

_DOUBLE_ESCAPES: Final[dict[str, str]] = {
    "n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\",
}


class EnvFileError(ValueError):
    """A ``.env`` file could not be parsed.

    The message names the file and the line *number*. It never quotes the
    line's content, because the content of a malformed credential line is
    still a credential.
    """


@dataclass(frozen=True)
class LoadResult:
    """What a load did -- names only, never values.

    Attributes:
        path: the file read, or ``None`` if there was none.
        applied: names written into the environment.
        already_set: names skipped because the real environment had them.
        empty: names present in the file but with a blank value. These are
            *not* applied, so a commented-out-by-emptying line behaves the way
            it looks like it should.
        warnings: human-readable, value-free notes (e.g. file permissions).
    """

    path: Path | None = None
    applied: tuple[str, ...] = ()
    already_set: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default=())

    @property
    def found(self) -> bool:
        return self.path is not None

    def summary(self) -> str:
        if not self.found:
            return "no .env file found"
        bits = [f"read {self.path}"]
        if self.applied:
            bits.append(f"set {len(self.applied)}: {', '.join(self.applied)}")
        if self.already_set:
            bits.append(
                f"kept {len(self.already_set)} already in the environment: "
                f"{', '.join(self.already_set)}"
            )
        if self.empty:
            bits.append(f"ignored {len(self.empty)} blank: {', '.join(self.empty)}")
        if not self.applied and not self.already_set:
            bits.append("no variables set")
        return "; ".join(bits)


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        body = raw[1:-1]
        if raw[0] == "'":
            return body  # single quotes are literal, as in POSIX shells
        out: list[str] = []
        i = 0
        while i < len(body):
            ch = body[i]
            if ch == "\\" and i + 1 < len(body):
                nxt = body[i + 1]
                if nxt in _DOUBLE_ESCAPES:
                    out.append(_DOUBLE_ESCAPES[nxt])
                    i += 2
                    continue
            out.append(ch)
            i += 1
        return "".join(out)
    # Unquoted: an inline comment terminates the value.
    return _INLINE_COMMENT_RE.sub("", raw).strip()


def parse_env_file(text: str, *, origin: str = ".env") -> dict[str, str]:
    """Parse ``.env`` text into a mapping. Pure; does not touch the environment.

    Raises:
        EnvFileError: on a line that is neither blank, a comment, nor
            ``NAME=value`` with a valid name. The error names the line number
            and never its content.
    """
    out: dict[str, str] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno == 1:
            line = line.lstrip("﻿")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export"):].lstrip()
        if "=" not in stripped:
            raise EnvFileError(
                f"{origin}: line {lineno} is not blank, a comment, or NAME=value"
            )
        name, _, raw = stripped.partition("=")
        name = name.strip()
        if not _NAME_RE.match(name):
            raise EnvFileError(
                f"{origin}: line {lineno} has an invalid variable name "
                f"(must match [A-Za-z_][A-Za-z0-9_]*)"
            )
        out[name] = _unquote(raw.strip())
    return out


def find_env_file(start: Path | str | None = None) -> Path | None:
    """Find ``.env`` at or above *start*, stopping at the filesystem root.

    Walking up means ``python -m crawler.cli`` works from a subdirectory. The
    walk stops at the first hit; it does not merge files, because merged
    credential files are impossible to reason about.
    """
    here = Path(start) if start is not None else Path(__file__).resolve().parent.parent
    here = here.resolve()
    if here.is_file():
        here = here.parent
    for candidate in (here, *here.parents):
        path = candidate / DEFAULT_ENV_FILENAME
        if path.is_file():
            return path
    return None


def describe_env_file(path: Path) -> tuple[str, ...]:
    """Value-free warnings about *path* as a place to keep secrets."""
    notes: list[str] = []
    try:
        mode = path.stat().st_mode
    except OSError:  # pragma: no cover - raced with a delete
        return ()
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        notes.append(
            f"{path} is readable beyond its owner (mode {stat.filemode(mode)}); "
            f"run: chmod 600 {path}"
        )
    return tuple(notes)


def load_env_file(
    path: Path | str | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
    override: bool = False,
    search_from: Path | str | None = None,
) -> LoadResult:
    """Seed the environment from a ``.env`` file.

    Args:
        path: the file to read. If ``None``, search upward for one.
        environ: mapping to mutate. Defaults to :data:`os.environ`.
        override: if true, let the file beat the real environment. Tests only.
        search_from: directory to begin the upward search from.

    Returns:
        A :class:`LoadResult`. A missing file is not an error -- it is the
        normal state of a fresh clone, and every keyed source already reports
        its own missing credential with a signup URL.
    """
    env = os.environ if environ is None else environ
    target = Path(path) if path is not None else find_env_file(search_from)
    if target is None or not target.is_file():
        return LoadResult()

    text = target.read_text(encoding="utf-8")
    values = parse_env_file(text, origin=str(target))

    applied: list[str] = []
    already: list[str] = []
    blank: list[str] = []
    for name, value in values.items():
        if not value:
            blank.append(name)
            continue
        if not override and env.get(name, "").strip():
            already.append(name)
            continue
        env[name] = value
        applied.append(name)

    return LoadResult(
        path=target,
        applied=tuple(applied),
        already_set=tuple(already),
        empty=tuple(blank),
        warnings=describe_env_file(target),
    )


# --- process-wide, once-only seeding ----------------------------------------
#
# Every path that reads a credential funnels through one of three places:
# `sources.present_keys()`, `connectors.base.credential()`, and the two
# connectors that read a second variable directly (Adzuna's app id, EPO's
# secret). Each calls `ensure_env_loaded()`.
#
# Seeding at those choke points rather than in each `main()` is deliberate.
# There is no single entry point -- there is the crawl CLI, `run_research()`
# called as a library by the /research skill, and two scripts -- and a design
# where someone can add a fifth entry point that silently cannot see `.env` is
# a design that will eventually do exactly that.
#
# It is safe to call from a query function because it cannot change an answer
# that was already correct: it never overwrites a set variable, and it runs at
# most once per process.

_LOADED: LoadResult | None = None


def ensure_env_loaded() -> LoadResult:
    """Seed ``os.environ`` from ``.env`` once per process. Idempotent."""
    global _LOADED
    if _LOADED is None:
        try:
            _LOADED = load_env_file()
        except (EnvFileError, OSError) as exc:
            # A broken `.env` must not take down a run that needs no keys at
            # all -- most of this project's sources are keyless. Record the
            # failure as a warning so `verify_keys` and `check_sources` can
            # surface it, and carry on with the real environment.
            _LOADED = LoadResult(warnings=(f"could not read .env: {exc}",))
    return _LOADED


def reset_env_loaded_for_tests() -> None:
    """Forget that a load happened. Tests only."""
    global _LOADED
    _LOADED = None
