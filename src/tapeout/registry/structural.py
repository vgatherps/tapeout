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
    if isinstance(value, UnboundScalar):
        value = value.value
    elif isinstance(value, StructuralScalar):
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

    def to_wire(self) -> int | float | bool:
        return self.value

    def to_tagged_wire(self) -> dict[str, Any]:
        return {"$kind": self.kind, "value": self.value}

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

    def to_wire(self) -> dict[str, int | float | bool]:
        return {k: v.to_wire() for k, v in self.fields}


@dataclass(frozen=True, slots=True)
class UnboundScalar:
    """Exact wire-decoded scalar awaiting registry type coercion (contract-less JSON only)."""

    value: int | float | bool

    def __post_init__(self) -> None:
        v: Any = self.value
        if isinstance(v, np.bool_):
            object.__setattr__(self, "value", bool(v))
        elif isinstance(v, bool):
            return
        elif isinstance(v, (int, np.integer)):
            object.__setattr__(self, "value", int(v))
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"UnboundScalar must not contain non-finite float {v!r}")
            object.__setattr__(self, "value", fv)
        else:
            raise TypeError(f"UnboundScalar expects bool/int/float, got {type(v).__name__}")

    def _identity_key(self) -> tuple[str, object]:
        if isinstance(self.value, bool):
            return ("raw_bool", self.value)
        if isinstance(self.value, int):
            return ("raw_int", self.value)
        return ("raw_float", struct.pack(">d", float(self.value)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnboundScalar):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        return hash(self._identity_key())

    def to_wire(self) -> int | float | bool:
        return self.value

    def format_token(self) -> str:
        if isinstance(self.value, bool):
            return "true" if self.value else "false"
        if isinstance(self.value, float):
            return repr(self.value)
        return str(self.value)


@dataclass(frozen=True, slots=True)
class UnboundStruct:
    """Exact wire-decoded flat struct awaiting registry type coercion (contract-less JSON only)."""

    fields: tuple[tuple[str, UnboundScalar | StructuralScalar], ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        items: list[tuple[str, UnboundScalar | StructuralScalar]] = []
        for fname, fval in self.fields:
            if not isinstance(fname, str) or not fname:
                raise ValueError(f"UnboundStruct field name must be non-empty str, got {fname!r}")
            if fname in seen:
                raise ValueError(f"duplicate UnboundStruct field {fname!r}")
            if not isinstance(fval, (UnboundScalar, StructuralScalar)):
                raise TypeError(
                    f"UnboundStruct field {fname!r} must be UnboundScalar or StructuralScalar, "
                    f"got {type(fval).__name__}"
                )
            seen.add(fname)
            items.append((fname, fval))
        if not items:
            raise ValueError("UnboundStruct must have at least one field")
        object.__setattr__(self, "fields", tuple(sorted(items, key=lambda kv: kv[0])))

    def as_dict(self) -> dict[str, UnboundScalar | StructuralScalar]:
        return dict(self.fields)

    def to_wire(self) -> dict[str, Any]:
        return {
            k: (
                {"$kind": v.kind, "value": v.to_wire()}
                if isinstance(v, StructuralScalar)
                else v.to_wire()
            )
            for k, v in self.fields
        }


type StructuralValue = StructuralScalar | StructuralStruct
type UnboundStructuralValue = UnboundScalar | UnboundStruct
type AnyStructuralValue = StructuralValue | UnboundStructuralValue


def is_bound_structural_value(value: Any) -> bool:
    """Return True if ``value`` is a fully typed ``StructuralScalar`` or ``StructuralStruct``."""
    return isinstance(value, (StructuralScalar, StructuralStruct))


def extract_struct_fields(value: Any, *, context: str) -> dict[str, Any]:
    """Extract declared field mapping from StructuralStruct, BaseModel, dataclass, or Mapping.

    For Pydantic ``BaseModel`` and ``@dataclass`` instances, reads declared fields directly
    via ``getattr`` rather than calling user hooks (``model_dump`` / ``as_dict``) so display
    helpers or serializers cannot alter C++ template specializations.
    """
    if isinstance(value, (StructuralStruct, UnboundStruct)):
        return dict(value.fields)
    if isinstance(value, BaseModel):
        return {name: getattr(value, name) for name in type(value).model_fields}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{context}: struct keys must be strings, got {k!r}")
            out[k] = v
        return out
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    raise ValueError(
        f"{context}: expected NTTP struct value (StructuralStruct, BaseModel, dataclass, or "
        f"mapping), got {type(value).__name__}"
    )


def _decode_tagged_scalar(raw: Mapping[str, Any], *, context: str) -> StructuralScalar | None:
    if "$kind" not in raw:
        return None
    if set(raw.keys()) != {"$kind", "value"}:
        raise ValueError(
            f"{context}: tagged structural scalar must contain exactly '$kind' and 'value', "
            f"got {sorted(raw.keys())!r}"
        )
    kind = raw["$kind"]
    if kind not in ("f64", "f32", "i64", "u64", "bool"):
        raise ValueError(f"{context}: invalid structural scalar $kind {kind!r}")
    val = coerce_scalar_raw(raw["value"], kind, context=context, as_value_error=True)
    return StructuralScalar(kind, val)


def unbound_from_wire(raw: Any, *, context: str) -> AnyStructuralValue:
    """Decode a raw JSON scalar, tagged scalar, or flat struct into an exact structural value."""
    if isinstance(raw, (StructuralScalar, StructuralStruct, UnboundScalar, UnboundStruct)):
        return raw
    if isinstance(raw, Mapping):
        tagged = _decode_tagged_scalar(raw, context=context)
        if tagged is not None:
            return tagged
        pairs: list[tuple[str, UnboundScalar | StructuralScalar]] = []
        all_typed = True
        for k, v in raw.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"{context}: struct field name must be non-empty str, got {k!r}")
            if isinstance(v, Mapping):
                sub_tagged = _decode_tagged_scalar(v, context=f"{context}.{k}")
                if sub_tagged is None:
                    raise ValueError(
                        f"{context}.{k}: nested structs are not supported in NTTP values"
                    )
                pairs.append((k, sub_tagged))
                continue
            all_typed = False
            try:
                pairs.append((k, UnboundScalar(v)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{context}.{k}: {exc}") from exc
        if not pairs:
            raise ValueError(f"{context}: NTTP struct must have at least one field")
        if all_typed:
            typed_pairs = tuple((k, v) for k, v in pairs if isinstance(v, StructuralScalar))
            return StructuralStruct(typed_pairs)
        return UnboundStruct(tuple(pairs))
    try:
        return UnboundScalar(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ValueType:
    """Structured concrete graph value type (family identity + named structural arg bindings).

    Parameter declaration order belongs strictly to the family declaration (``TypeSpec``);
    ``ValueType.args`` stores bindings in canonical sorted parameter-name order.
    """

    family: str
    args: tuple[tuple[str, AnyStructuralValue], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.family, str) or not self.family:
            raise ValueError(f"ValueType family must be a non-empty str, got {self.family!r}")
        if "<" in self.family or ">" in self.family:
            raise ValueError(
                f"ValueType family {self.family!r} must be a bare family name without '<...>'; "
                f"pass template arguments via ValueType.args"
            )
        seen: set[str] = set()
        items: list[tuple[str, AnyStructuralValue]] = []
        for name, val in self.args:
            if not isinstance(name, str) or not name:
                raise ValueError(f"ValueType arg name must be a non-empty str, got {name!r}")
            if name in seen:
                raise ValueError(f"ValueType {self.family!r} has duplicate arg {name!r}")
            if not isinstance(
                val, (StructuralScalar, StructuralStruct, UnboundScalar, UnboundStruct)
            ):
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

    @property
    def is_bound(self) -> bool:
        """Return True when every argument is a typed StructuralScalar or StructuralStruct."""
        return all(is_bound_structural_value(v) for _, v in self.args)

    def arg_map(self) -> dict[str, AnyStructuralValue]:
        return dict(self.args)

    def to_wire(self) -> str | dict[str, Any]:
        """Serialize for graph.json v2: bare str if plain, structured object if parameterized."""
        if not self.args:
            return self.family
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
            if isinstance(v, (StructuralScalar, UnboundScalar)):
                tok = v.format_token()
            else:
                inner = ",".join(f"{fk}={fv.format_token()}" for fk, fv in v.fields)
                tok = "{" + inner + "}"
            parts.append(f"{k}={tok}")
        return f"{self.family}<{', '.join(parts)}>"

    def __str__(self) -> str:
        return self.format_display()


def coerce_value_type_input(value: ValueType | str, *, context: str = "type") -> ValueType:
    """Accept a ``ValueType`` or a bare non-parameterized family name string."""
    if isinstance(value, ValueType):
        return value
    if isinstance(value, str):
        return ValueType.plain(value)
    raise TypeError(f"{context} must be ValueType or str, got {type(value).__name__}")


def value_type_from_wire(raw: Any, *, context: str = "type") -> ValueType:
    """Decode a ``graph.json`` v2 concrete type (bare string or ``{'family', 'args'}`` object)."""
    if isinstance(raw, ValueType):
        return raw
    if isinstance(raw, str):
        return ValueType.plain(raw)
    if isinstance(raw, Mapping):
        allowed_keys = {"family", "args"}
        extra = sorted(set(raw.keys()) - allowed_keys)
        if extra:
            raise ValueError(f"{context}: unexpected keys {extra} in structured type")
        family = raw.get("family")
        if not isinstance(family, str) or not family:
            raise ValueError(f"{context}: structured type requires non-empty 'family' string")
        raw_args = raw.get("args")
        if raw_args is None:
            return ValueType.plain(family)
        if not isinstance(raw_args, Mapping):
            raise ValueError(
                f"{context}: structured type 'args' must be an object, "
                f"got {type(raw_args).__name__}"
            )
        pairs: list[tuple[str, AnyStructuralValue]] = []
        for k, v in raw_args.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"{context}: type arg name must be non-empty str, got {k!r}")
            pairs.append((k, unbound_from_wire(v, context=f"{context}.args[{k!r}]")))
        return ValueType(family=family, args=tuple(pairs))
    raise ValueError(f"{context}: expected type string or object, got {type(raw).__name__}")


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
