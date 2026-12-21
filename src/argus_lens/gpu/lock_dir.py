"""Setup commands that would make the GPU lock directory world-writable (ADR-0014)."""

from __future__ import annotations

import re

# install/mkdir take -m/--mode; chmod's first non-option token is the mode.
_COMMAND = re.compile(r"\b(install|mkdir|chmod)\b")
_INSTALL_MODE = re.compile(r"(?:--mode|-m)(?:=|\s*)([0-7]{3,5})\b")
_COMMAND_END = re.compile(r"\s*(?:&&|\|\||[;|])\s*")
_MODE_PUNCT = "`\"'.,;:()"


def _other_write(mode: str) -> bool:
    """True when an octal mode sets the other-write bit (world-writable)."""
    return bool(int(mode, 8) & 0o002)


def _command_tail(rest: str) -> str:
    """Arguments of this command only, not a later command on the same line."""
    return _COMMAND_END.split(rest, maxsplit=1)[0]


def _chmod_mode(rest: str) -> str | None:
    """The octal mode chmod would apply, ignoring leading options.

    ``--`` only ends the options: the token after it is the mode (``chmod -- 1777 /path``).
    """
    options = True
    for token in _command_tail(rest).split():
        if options and token == "--":
            options = False
            continue
        if options and token.startswith("-"):
            continue
        mode = token.split(",", 1)[0].strip(_MODE_PUNCT)
        if re.fullmatch(r"[0-7]{3,5}", mode):
            return mode
        return None
    return None


def world_writable_setup(text: str) -> str | None:
    """Return the first line whose install, mkdir, or chmod sets the other-write bit.

    ``1777``, ``0777``, ``777``, and any other octal mode with that bit
    (``666``, ``707``, ``--mode=1777``, ``-m1777``) count. A prose mention of
    ``1777`` with no such command does not, and group-only modes such as
    ``2770`` do not.
    """
    for line in text.splitlines():
        for match in _COMMAND.finditer(line):
            rest = _command_tail(line[match.end() :])
            if match.group(1) == "chmod":
                mode = _chmod_mode(rest)
            else:
                found = _INSTALL_MODE.search(rest)
                mode = found.group(1) if found else None
            if mode is not None and _other_write(mode):
                return line
    return None
