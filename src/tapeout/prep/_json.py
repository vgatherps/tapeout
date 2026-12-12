"""Strict RFC-8259 JSON loader rejecting duplicate keys and non-finite numbers."""

from __future__ import annotations

import json
import math
from typing import Any, NoReturn

from tapeout.prep.errors import GraphPrepError


def loads_strict_json(
    text: str,
    *,
    context: str = "JSON",
    error_cls: type[Exception] = GraphPrepError,
) -> Any:
    """Parse strict RFC-8259 JSON, rejecting duplicate object keys and non-finite numbers."""

    def _reject_constant(token: str) -> NoReturn:
        raise error_cls(f"non-standard JSON constant {token!r} is not allowed in {context}")

    def _parse_finite_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise error_cls(f"non-finite numeric literal {token!r} is not allowed in {context}")
        return val

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise error_cls(f"duplicate JSON object key {key!r} in {context}")
            obj[key] = value
        return obj

    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_no_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise error_cls(f"invalid {context}: {exc}") from exc
