"""Turn an answer into its task's shape and compare it with the ground truth (#161).

An answer comes from one of two places: the rows an SQL statement returned (the no-tools arm, and the reference
SQL), or the JSON value an agent gave. Both are normalised to the same form before they are compared, so a
number that arrives as ``"47"``, ``47`` or ``47.0`` is the same answer.
"""

from __future__ import annotations

import re
from typing import Any

SHAPES = ("number", "text", "set", "list", "map")

FORMATS = {
    "number": "a JSON number",
    "text": "a JSON string",
    "set": "a JSON array of strings (order does not matter)",
    "list": "a JSON array of strings, in the order asked for",
    "map": "a JSON object whose keys are strings and whose values are numbers",
}

SQL_COLUMNS = {
    "number": "one row with one column holding the number",
    "text": "one row with one column holding the text",
    "set": "one row per item, with the item in the first column",
    "list": "one row per item in the order asked for, with the item in the first column",
    "map": "one row per key, with the key in the first column and its number in the second",
}


class BadAnswer(ValueError):
    """The answer is not in the task's shape."""


def _number(value: Any) -> float:
    """*value* as a float; a bool or a non-numeric string is refused."""
    if isinstance(value, bool) or value is None:
        raise BadAnswer(f"not a number: {value!r}")
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError as error:
        raise BadAnswer(f"not a number: {value!r}") from error


def _text(value: Any) -> str:
    """*value* as text with whitespace runs collapsed."""
    if isinstance(value, dict | list) or value is None:
        raise BadAnswer(f"not text: {value!r}")
    return re.sub(r"\s+", " ", str(value)).strip()


def normalise(shape: str, value: Any) -> Any:
    """*value* in the canonical form of *shape*. Raises :class:`BadAnswer` when it does not fit."""
    if shape == "number":
        return _number(value)
    if shape == "text":
        return _text(value)
    if shape in ("set", "list"):
        if not isinstance(value, list | tuple | set | frozenset):
            raise BadAnswer(f"not an array: {value!r}")
        items = [_text(item) for item in value]
        return sorted(set(items)) if shape == "set" else items
    if shape == "map":
        if not isinstance(value, dict):
            raise BadAnswer(f"not an object: {value!r}")
        return {_text(key): _number(number) for key, number in value.items()}
    raise ValueError(f"Unknown shape: {shape}")


def from_rows(shape: str, rows: list[dict[str, Any]]) -> Any:
    """The answer a result set gives, read by column position as the task's instructions describe."""
    cells = [list(row.values()) for row in rows]
    if any(not row for row in cells):
        raise BadAnswer("a row with no columns")
    if shape in ("number", "text"):
        if len(cells) != 1:
            raise BadAnswer(f"expected one row, got {len(cells)}")
        return normalise(shape, cells[0][0])
    if shape in ("set", "list"):
        return normalise(shape, [row[0] for row in cells])
    if any(len(row) < 2 for row in cells):
        raise BadAnswer("expected two columns")
    keys = [_text(row[0]) for row in cells]
    if len(set(keys)) != len(keys):  # a dict would keep the last row of each key and hide the malformed answer
        raise BadAnswer(f"a key appears in more than one row: {sorted({k for k in keys if keys.count(k) > 1})}")
    return normalise(shape, {str(row[0]): row[1] for row in cells})


def same(shape: str, answer: Any, truth: Any, tolerance: float = 0.0) -> bool:
    """Whether two normalised answers agree. Numbers may differ by *tolerance* (plus float rounding)."""
    slack = tolerance + 1e-9
    if shape == "number":
        return abs(answer - truth) <= slack
    if shape == "map":
        return answer.keys() == truth.keys() and all(abs(answer[key] - truth[key]) <= slack for key in truth)
    return answer == truth
