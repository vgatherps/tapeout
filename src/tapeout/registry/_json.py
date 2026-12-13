"""Strict RFC-8259 JSON loading and compact typed field validators."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn


class _StrictJsonHookError(Exception):
    """Internal error raised by strict JSON hooks to preserve exact diagnostics."""


def loads_strict_json(
    text: str,
    *,
    context: str = "JSON",
    error_cls: type[Exception] = ValueError,
) -> Any:
    """Parse strict RFC-8259 JSON, rejecting duplicate object keys and non-finite numbers."""

    def _reject_constant(token: str) -> NoReturn:
        raise _StrictJsonHookError(
            f"non-standard JSON constant {token!r} is not allowed in {context}"
        )

    def _parse_finite_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise _StrictJsonHookError(
                f"non-finite numeric literal {token!r} is not allowed in {context}"
            )
        return val

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise _StrictJsonHookError(f"duplicate JSON object key {key!r} in {context}")
            obj[key] = value
        return obj

    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_no_duplicate_keys,
        )
    except _StrictJsonHookError as exc:
        raise error_cls(str(exc)) from None
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise error_cls(f"invalid {context}: {exc}") from exc


def load_strict_json_object(
    source: Mapping[str, Any] | str | Path,
    *,
    context: str = "JSON",
    error_cls: type[Exception] = ValueError,
) -> Mapping[str, Any]:
    """Load a JSON object from a mapping, raw JSON string, or file ``Path``."""
    data: Any
    if isinstance(source, Path):
        data = loads_strict_json(
            source.read_text(encoding="utf-8"),
            context=context,
            error_cls=error_cls,
        )
    elif isinstance(source, str):
        data = loads_strict_json(source, context=context, error_cls=error_cls)
    else:
        data = source

    if not isinstance(data, Mapping):
        raise error_cls(f"{context} root must be an object, got {type(data).__name__}")
    return data


def require_mapping(
    raw: Any,
    *,
    context: str,
    error_cls: type[Exception] = ValueError,
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise error_cls(f"{context} must be an object, got {type(raw).__name__}")
    return raw


def require_list(
    raw: Any,
    *,
    context: str,
    non_empty: bool = False,
    error_cls: type[Exception] = ValueError,
) -> list[Any]:
    if not isinstance(raw, list):
        raise error_cls(f"{context} must be a list, got {type(raw).__name__}")
    if non_empty and not raw:
        raise error_cls(f"{context} must be a non-empty list")
    return raw


def require_str(
    raw: Any,
    *,
    context: str,
    non_empty: bool = True,
    error_cls: type[Exception] = ValueError,
) -> str:
    if not isinstance(raw, str):
        raise error_cls(f"{context} must be a string, got {type(raw).__name__}")
    if non_empty and not raw:
        raise error_cls(f"{context} must be a non-empty string")
    return raw


def require_bool(
    raw: Any,
    *,
    context: str,
    error_cls: type[Exception] = ValueError,
) -> bool:
    if not isinstance(raw, bool):
        raise error_cls(f"{context} must be a bool, got {raw!r}")
    return raw


def require_int(
    raw: Any,
    *,
    context: str,
    min_value: int | None = None,
    max_value: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise error_cls(f"{context} must be an integer, got {raw!r}")
    if min_value is not None and raw < min_value:
        raise error_cls(f"{context} must be >= {min_value}, got {raw!r}")
    if max_value is not None and raw > max_value:
        raise error_cls(f"{context} must be <= {max_value}, got {raw!r}")
    return raw


def checked_finite_float(
    raw: Any,
    *,
    context: str,
    max_abs: float | None = None,
    error_cls: type[Exception] = ValueError,
) -> float:
    """Convert ``raw`` to a finite ``float``, turning ``OverflowError`` into ``error_cls``."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise error_cls(f"{context} must be a finite number, got {raw!r}")
    try:
        fval = float(raw)
    except OverflowError as exc:
        raise error_cls(f"{context} overflows finite float range") from exc
    if not math.isfinite(fval):
        raise error_cls(f"{context} must be finite, got {raw!r}")
    if max_abs is not None and abs(fval) > max_abs:
        raise error_cls(f"{context} overflows target float range (max {max_abs})")
    return fval
