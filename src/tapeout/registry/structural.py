"""Canonical immutable structural values and concrete graph value types.

This module is the single source of truth for:
- Exact integer-to-floating-point and binary32/binary64 validation (no silent rounding).
- Immutable, hashable C++20 structural values (``StructuralScalar``, ``StructuralStruct``)
  with exact type- and signed-zero-preserving equality and hashing.
- Structured concrete graph value types (``ValueType``) carrying family identity and named
  structural argument bindings, eliminating string-formatted concrete types internally.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1
F32_MAX = 3.4028234663852886e38

_F32_MAX_INT = ((1 << 24) - 1) << 104
_F64_MAX_INT = ((1 << 53) - 1) << 971

type NttpScalarKind = Literal["f64", "f32", "i64", "u64", "bool"]
NTTP_SCALAR_KINDS: frozenset[str] = frozenset({"f64", "f32", "i64", "u64", "bool"})


def _exact_int_to_float(
    ival: int,
    *,
    precision: int,
    max_int: int,
    target: str,
    context: str,
) -> float:
    """Convert ``ival`` to ``float`` only when ``target`` can represent it exactly."""
    if ival == 0:
        return 0.0
    mag = abs(ival)
    if mag > max_int:
        raise ValueError(f"{context}={ival} overflows finite float ({target})")
    trailing_zeros = (mag & -mag).bit_length() - 1
    if mag.bit_length() - trailing_zeros > precision:
        raise ValueError(f"{context}={ival} cannot be represented exactly as {target}")
    return float(ival)


def exact_int_to_f32(ival: int, *, context: str) -> float:
    """Convert an integer to binary32 ``float``, rejecting overflow or precision loss."""
    return _exact_int_to_float(
        ival, precision=24, max_int=_F32_MAX_INT, target="f32", context=context
    )


def exact_int_to_f64(ival: int, *, context: str) -> float:
    """Convert an integer to binary64 ``float``, rejecting overflow or precision loss."""
    return _exact_int_to_float(
        ival, precision=53, max_int=_F64_MAX_INT, target="f64", context=context
    )


def normalize_f32(value: Any, *, context: str, as_value_error: bool = True) -> float:
    """Validate a finite ``f32`` numeric value (exact for ints, binary32-normalized for floats)."""
    err_cls = ValueError if as_value_error else TypeError
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise err_cls(f"{context} must be a finite float (f32), got {type(value).__name__}")

    if isinstance(value, (int, np.integer)):
        return exact_int_to_f32(int(value), context=context)

    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{context} must be a finite float")
    if abs(fval) > F32_MAX:
        raise ValueError(f"{context}={fval!r} overflows target float (f32)")
    try:
        return float(struct.unpack(">f", struct.pack(">f", fval))[0])
    except OverflowError as exc:
        raise ValueError(f"{context} overflows target float (f32)") from exc


def coerce_scalar_raw(
    value: Any,
    kind: str,
    *,
    context: str,
    as_value_error: bool = True,
) -> int | float | bool:
    """Validate and normalize a single structural scalar value without bounds checks."""
    if isinstance(value, StructuralScalar):
        if value.kind != kind:
            err_cls = ValueError if as_value_error else TypeError
            raise err_cls(f"{context} expected {kind}, got StructuralScalar({value.kind!r})")
        return value.value

    err_cls = ValueError if as_value_error else TypeError
    match kind:
        case "f64":
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise err_cls(
                    f"{context} expected finite float (f64), got {type(value).__name__}"
                )
            if isinstance(value, (int, np.integer)):
                return exact_int_to_f64(int(value), context=context)
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"{context} must be a finite float")
            return fval
        case "f32":
            return normalize_f32(value, context=context, as_value_error=as_value_error)
        case "i64":
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise err_cls(f"{context} expected int (i64), got {type(value).__name__}")
            ival = int(value)
            if not (I64_MIN <= ival <= I64_MAX):
                raise ValueError(f"{context}={ival} overflows i64 range")
            return ival
        case "u64":
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise err_cls(
                    f"{context} expected non-negative int (u64), got {type(value).__name__}"
                )
            ival = int(value)
            if not (0 <= ival <= U64_MAX):
                raise ValueError(f"{context}={ival} out of u64 range [0, 2^64-1]")
            return ival
        case "bool":
            if not isinstance(value, (bool, np.bool_)):
                raise err_cls(f"{context} expected bool, got {type(value).__name__}")
            return bool(value)
        case _:
            raise ValueError(f"{context}: unsupported NTTP scalar type {kind!r}")


@dataclass(frozen=True, slots=True)
class StructuralScalar:
    """Exact, hashable C++20 structural scalar value.

    Equality and hashing preserve both ``kind`` and IEEE-754 bit patterns
    (keeping ``-0.0`` distinct from ``+0.0``, ``f32`` distinct from ``f64``,
    and ``bool`` distinct from ``int``).
    """

    kind: NttpScalarKind
    value: int | float | bool

    def __post_init__(self) -> None:
        if self.kind not in NTTP_SCALAR_KINDS:
            raise ValueError(f"unsupported StructuralScalar kind {self.kind!r}")
        norm = coerce_scalar_raw(
            self.value, self.kind, context=f"StructuralScalar({self.kind!r})"
        )
        object.__setattr__(self, "value", norm)

    def _identity_key(self) -> tuple[str, object]:
        if self.kind == "f64":
            return ("f64", struct.pack(">d", float(self.value)))
        if self.kind == "f32":
            return ("f32", struct.pack(">f", float(self.value)))
        return (self.kind, self.value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructuralScalar):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        return hash(self._identity_key())

    def to_wire(self) -> dict[str, Any]:
        """Serialize as strict tagged wire object ``{"kind": ..., "value": ...}``."""
        return {"kind": self.kind, "value": self.value}

    def format_token(self) -> str:
        if isinstance(self.value, bool):
            return "true" if self.value else "false"
        if isinstance(self.value, float):
            return repr(self.value)
        return str(self.value)


@dataclass(frozen=True, slots=True)
class StructuralStruct:
    """Exact, hashable C++20 flat structural aggregate value (sorted named fields)."""

    fields: tuple[tuple[str, StructuralScalar], ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        items: list[tuple[str, StructuralScalar]] = []
        for fname, fval in self.fields:
            if not isinstance(fname, str) or not fname:
                raise ValueError(
                    f"StructuralStruct field name must be non-empty str, got {fname!r}"
                )
            if fname in seen:
                raise ValueError(f"duplicate StructuralStruct field {fname!r}")
            if not isinstance(fval, StructuralScalar):
                raise TypeError(
                    f"StructuralStruct field {fname!r} must be StructuralScalar, "
                    f"got {type(fval).__name__}"
                )
            seen.add(fname)
            items.append((fname, fval))
        if not items:
            raise ValueError("StructuralStruct must have at least one field")
        object.__setattr__(self, "fields", tuple(sorted(items, key=lambda kv: kv[0])))

    def as_dict(self) -> dict[str, StructuralScalar]:
        return dict(self.fields)

    def __getitem__(self, key: str) -> StructuralScalar:
        for k, v in self.fields:
            if k == key:
                return v
        raise KeyError(key)

    def to_wire(self) -> dict[str, Any]:
        """Serialize as strict tagged wire object ``{"kind": "struct", "value": {...}}``."""
        return {"kind": "struct", "value": {k: v.to_wire() for k, v in self.fields}}


type StructuralValue = StructuralScalar | StructuralStruct

_STRUCTURAL_WIRE_KEYS = frozenset({"kind", "value"})
_VALUE_TYPE_WIRE_KEYS = frozenset({"family", "args"})


def extract_struct_fields(value: Any, *, context: str) -> dict[str, Any]:
    """Extract declared field mapping from StructuralStruct, BaseModel, dataclass, or Mapping.

    For Pydantic ``BaseModel`` and ``@dataclass`` instances, reads declared fields directly
    via ``getattr`` rather than calling user hooks (``model_dump`` / ``as_dict``) or ``Mapping``
    methods so display helpers or serializers cannot alter C++ template specializations.
    """
    if isinstance(value, StructuralStruct):
        return dict(value.fields)
    if isinstance(value, StructuralScalar):
        raise ValueError(
            f"{context}: expected NTTP struct value, got StructuralScalar({value.kind!r})"
        )
    if isinstance(value, BaseModel):
        return {name: getattr(value, name) for name in type(value).model_fields}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{context}: struct keys must be strings, got {k!r}")
            out[k] = v
        return out
    raise ValueError(
        f"{context}: expected NTTP struct value (StructuralStruct, BaseModel, dataclass, or "
        f"mapping), got {type(value).__name__}"
    )


def structural_value_from_wire(raw: Any, *, context: str = "structural value") -> StructuralValue:
    """Decode a strict tagged wire object ``{"kind": ..., "value": ...}`` into a StructuralValue.

    No bare scalars, bare structs, or untagged shorthands are accepted.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{context}: expected tagged structural object {{\"kind\", \"value\"}}, "
            f"got {type(raw).__name__}"
        )
    keys = set(raw.keys())
    if keys != _STRUCTURAL_WIRE_KEYS:
        missing = sorted(_STRUCTURAL_WIRE_KEYS - keys)
        extra = sorted(keys - _STRUCTURAL_WIRE_KEYS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing key(s) {missing}")
        if extra:
            parts.append(f"unexpected key(s) {extra}")
        raise ValueError(
            f"{context}: tagged structural value must contain exactly 'kind' and 'value' "
            f"({', '.join(parts)})"
        )
    kind = raw["kind"]
    payload = raw["value"]
    if kind == "struct":
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"{context}: struct payload must be an object, got {type(payload).__name__}"
            )
        if not payload:
            raise ValueError(f"{context}: structural struct must have at least one field")
        pairs: list[tuple[str, StructuralScalar]] = []
        for fname, fraw in payload.items():
            if not isinstance(fname, str) or not fname:
                raise ValueError(
                    f"{context}: struct field name must be non-empty str, got {fname!r}"
                )
            decoded = structural_value_from_wire(fraw, context=f"{context}.{fname}")
            if not isinstance(decoded, StructuralScalar):
                raise ValueError(
                    f"{context}.{fname}: nested struct is not supported in structural struct"
                )
            pairs.append((fname, decoded))
        return StructuralStruct(tuple(pairs))
    if kind in ("f64", "f32", "i64", "u64", "bool"):
        norm = coerce_scalar_raw(payload, kind, context=context, as_value_error=True)
        return StructuralScalar(kind, norm)
    raise ValueError(
        f"{context}: unknown structural value kind {kind!r} "
        f"(expected one of 'bool', 'f32', 'f64', 'i64', 'struct', 'u64')"
    )


@dataclass(frozen=True, slots=True)
class ValueType:
    """Structured concrete graph value type (family identity + named structural arg bindings).

    Parameter declaration order belongs strictly to the family declaration (``TypeSpec``);
    ``ValueType.args`` stores bindings in canonical sorted parameter-name order.
    """

    family: str
    args: tuple[tuple[str, StructuralValue], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.family, str) or not self.family:
            raise ValueError(f"ValueType family must be a non-empty str, got {self.family!r}")
        if "<" in self.family or ">" in self.family:
            raise ValueError(
                f"ValueType family {self.family!r} must be a bare family name without '<...>'; "
                f"pass template arguments via ValueType.args"
            )
        seen: set[str] = set()
        items: list[tuple[str, StructuralValue]] = []
        for name, val in self.args:
            if not isinstance(name, str) or not name:
                raise ValueError(f"ValueType arg name must be non-empty str, got {name!r}")
            if name in seen:
                raise ValueError(f"ValueType {self.family!r} has duplicate arg {name!r}")
            if not isinstance(val, (StructuralScalar, StructuralStruct)):
                raise TypeError(
                    f"ValueType {self.family!r} arg {name!r} must be a StructuralValue, "
                    f"got {type(val).__name__}"
                )
            seen.add(name)
            items.append((name, val))
        object.__setattr__(self, "args", tuple(sorted(items, key=lambda kv: kv[0])))

    @classmethod
    def plain(cls, family: str) -> ValueType:
        """Construct a non-parameterized concrete value type."""
        return cls(family=family, args=())

    @property
    def is_parameterized(self) -> bool:
        return bool(self.args)

    def arg_map(self) -> dict[str, StructuralValue]:
        return dict(self.args)

    def to_wire(self) -> dict[str, Any]:
        """Serialize as strict wire object ``{"family": ..., "args": {...}}``."""
        return {
            "family": self.family,
            "args": {k: v.to_wire() for k, v in self.args},
        }

    def format_display(self) -> str:
        """Human-readable display spelling (e.g. ``'F64'`` or ``'Matrix<cols=5, rows=3>'``)."""
        if not self.args:
            return self.family
        parts: list[str] = []
        for k, v in self.args:
            if isinstance(v, StructuralScalar):
                tok = v.format_token()
            else:
                inner = ",".join(f"{fk}={fv.format_token()}" for fk, fv in v.fields)
                tok = "{" + inner + "}"
            parts.append(f"{k}={tok}")
        return f"{self.family}<{', '.join(parts)}>"

    def __str__(self) -> str:
        return self.format_display()


def coerce_value_type_input(value: ValueType | str, *, context: str = "type") -> ValueType:
    """Authoring boundary helper accepting a ``ValueType`` or a plain family name string."""
    if isinstance(value, ValueType):
        return value
    if isinstance(value, str):
        return ValueType.plain(value)
    raise TypeError(f"{context} must be ValueType or str, got {type(value).__name__}")


def value_type_from_wire(raw: Any, *, context: str = "type") -> ValueType:
    """Decode a strict wire concrete type ``{"family": str, "args": {str: tagged}}``.

    No bare string shorthand or missing ``args`` key is accepted.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{context}: expected structured type object {{\"family\", \"args\"}}, "
            f"got {type(raw).__name__}"
        )
    keys = set(raw.keys())
    if keys != _VALUE_TYPE_WIRE_KEYS:
        missing = sorted(_VALUE_TYPE_WIRE_KEYS - keys)
        extra = sorted(keys - _VALUE_TYPE_WIRE_KEYS)
        parts: list[str] = []
        if missing:
            parts.append(f"missing key(s) {missing}")
        if extra:
            parts.append(f"unexpected key(s) {extra}")
        raise ValueError(
            f"{context}: structured type must contain exactly 'family' and 'args' "
            f"({', '.join(parts)})"
        )
    family = raw["family"]
    if not isinstance(family, str) or not family:
        raise ValueError(f"{context}: structured type requires non-empty 'family' string")
    raw_args = raw["args"]
    if not isinstance(raw_args, Mapping):
        raise ValueError(
            f"{context}: structured type 'args' must be an object, got {type(raw_args).__name__}"
        )
    pairs: list[tuple[str, StructuralValue]] = []
    for k, v in raw_args.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{context}: type arg name must be non-empty str, got {k!r}")
        pairs.append((k, structural_value_from_wire(v, context=f"{context}.args[{k!r}]")))
    return ValueType(family=family, args=tuple(pairs))


def exact_wire_equal(a: Any, b: Any) -> bool:
    """Bit-exact equality for scalar/float/dict/list JSON-like values (preserves -0.0 and types)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack(">d", a) == struct.pack(">d", b)
    if isinstance(a, Mapping):
        if a.keys() != b.keys():
            return False
        return all(exact_wire_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact_wire_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)
