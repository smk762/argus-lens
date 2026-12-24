"""Setup commands that would make the GPU lock directory world-writable (ADR-0014)."""

from __future__ import annotations

import re

# install/mkdir take -m/--mode (including combined short flags like -dm1777); chmod's first non-option token is the mode.
_COMMAND = re.compile(r"\b(install|mkdir|chmod)\b")
_OCTAL_MODE = re.compile(r"(?:0[oO])?[0-7]{3,5}")
# No permission letters is a clause too: ``o=`` clears every bit for others.
_SYMBOLIC_CLAUSE = re.compile(r"([ugoa]*)([+=-])([rwxXst]*)")
_INSTALL_MODE = re.compile(r"(?<![\w-])(?:--mode(?:\s+|=)|-[A-Za-z]*m(?:=|\s*))([^\s;|&#]+)")
_COMMAND_END = re.compile(r"\s*(?:&&|\|\||[;|])\s*")
_MODE_PUNCT = "`\"'.,;:()"


def _other_write(mode: str) -> bool:
    """True when an octal mode sets the other-write bit (world-writable)."""
    octal = mode[2:] if mode.lower().startswith("0o") else mode
    return bool(int(octal, 8) & 0o002)


def _mode_is_world_writable(mode: str) -> bool:
    """True when an octal or symbolic mode grants write permission to others.

    Symbolic clauses apply left to right (``+`` sets, ``-`` clears, ``=``
    replaces). Only the other-write bit left at the end counts.
    """
    cleaned = mode.strip(_MODE_PUNCT)
    if not cleaned:
        return False
    if _OCTAL_MODE.fullmatch(cleaned):
        return _other_write(cleaned)
    # Relative to a mode with no bits set: a clause grants other-write only if
    # applying it leaves that bit on. A later clause can revoke an earlier one.
    other_write = False
    for clause in cleaned.split(","):
        match = _SYMBOLIC_CLAUSE.fullmatch(clause.strip(_MODE_PUNCT))
        if not match:
            continue
        who, op, perms = match.group(1), match.group(2), match.group(3)
        if who and "a" not in who and "o" not in who:
            continue
        grants = "w" in perms
        if op == "+":
            other_write = other_write or grants
        elif op == "-":
            if grants:
                other_write = False
        else:
            other_write = grants
    return other_write


def _is_symbolic_mode(mode: str) -> bool:
    """True when every clause of *mode* is a symbolic one, and there is at least one."""
    clauses = [clause for part in mode.split(",") if (clause := part.strip(_MODE_PUNCT))]
    return bool(clauses) and all(_SYMBOLIC_CLAUSE.fullmatch(clause) for clause in clauses)


def _command_tail(rest: str) -> str:
    """Arguments of this command only, not a later command on the same line."""
    return _COMMAND_END.split(rest, maxsplit=1)[0]


def _chmod_mode(rest: str) -> str | None:
    """The mode token chmod would apply, ignoring leading options.

    ``--`` only ends the options: the token after it is the mode (``chmod -- 1777 /path``). A token that starts
    with ``-`` is the mode when it reads as one (``-w``, ``-x,o+w``); chmod's own options (``-R``, ``-v``) don't.
    """
    options = True
    for token in _command_tail(rest).split():
        if options and token == "--":
            options = False
            continue
        if options and token.startswith("-") and not _is_symbolic_mode(token):
            continue
        cleaned = token.strip(_MODE_PUNCT)
        return cleaned if _OCTAL_MODE.fullmatch(cleaned) or _is_symbolic_mode(cleaned) else None
    return None


def world_writable_setup(text: str) -> str | None:
    """Return the first line whose install, mkdir, or chmod sets the other-write bit.

    ``1777``, ``0777``, ``777``, ``0o666``, symbolic forms like ``a+rw`` or
    ``o+w``, and combined flags (``--mode=1777``, ``-dm1777``, ``-m=1777``)
    count. A prose mention of ``1777`` with no such command does not, and
    group-only modes such as ``2770`` or ``g+w`` do not.
    """
    for line in text.splitlines():
        for match in _COMMAND.finditer(line):
            rest = _command_tail(line[match.end() :])
            if match.group(1) == "chmod":
                mode = _chmod_mode(rest)
            else:
                found = _INSTALL_MODE.search(rest)
                mode = found.group(1) if found else None
            if mode is not None and _mode_is_world_writable(mode):
                return line
    return None
