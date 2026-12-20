"""Immutable, natively hashable Graph IR node definitions."""

from __future__ import annotations

import math
import struct
from collections.abc import Hashable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import SerializerFunctionWrapHandler, StrictStr, model_serializer
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tapeout.ir.refs import EventRef, Link
from tapeout.registry.structural import (
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    ValueType,
    coerce_value_type_input,
)


def _validate_positive_shape(shape: tuple[int, ...], *, context: str) -> None:
    if len(shape) not in (1, 2):
        raise ValueError(f"{context} supports rank 1 or 2, got shape {shape}")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int):
            raise TypeError(f"{context} dimensions must be ints (not bool), got {type(d).__name__}")
        if d < 1:
            raise ValueError(f"{context} dimensions must be >= 1, got {shape}")


@dataclass(frozen=True)
class TensorSpec:
    """A tensor edge reference paired with its concrete static shape."""

    ref: Link
    shape: tuple[int, ...]


@dataclass(frozen=True)
class EventTensorSpec:
    """A triggered tensor edge reference paired with its concrete static shape."""

    ref: EventRef
    shape: tuple[int, ...]


@dataclass(frozen=True)
class DimIndex:
    """Selects a single index along an axis (removes that axis)."""

    index: int


@dataclass(frozen=True)
class DimRange:
    """Selects a half-open slice [start, stop) with positive step along an axis."""

    start: int
    stop: int
    step: int = 1

    @property
    def length(self) -> int:
        if self.stop <= self.start:
            return 0
        return (self.stop - self.start + self.step - 1) // self.step


type DimSpec = DimIndex | DimRange


@dataclass(frozen=True, init=False)
class ExternalDecl:
    """Graph external input declaration (scalar when ``shape is None``, tensor otherwise)."""

    name: str
    value_type: ValueType
    shape: tuple[int, ...] | None = None

    def __init__(
        self,
        name: str,
        type_name: ValueType | str,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        if not name:
            raise ValueError("external name must be non-empty")
        vt = coerce_value_type_input(type_name, context=f"external {name!r}")
        if shape is not None:
            _validate_positive_shape(shape, context=f"external {name!r}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "value_type", vt)
        object.__setattr__(self, "shape", shape)

    @property
    def is_tensor(self) -> bool:
        return self.shape is not None


@dataclass(frozen=True, init=False)
class OutputDecl:
    """Registered named graph output declaration."""

    name: str
    ref: Link
    value_type: ValueType
    shape: tuple[int, ...] | None = None

    def __init__(
        self,
        name: str,
        ref: Link,
        type_name: ValueType | str,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        vt = coerce_value_type_input(type_name, context=f"output {name!r}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "ref", ref)
        object.__setattr__(self, "value_type", vt)
        object.__setattr__(self, "shape", shape)


# Leave Pydantic's own serialization context untouched for user-defined serializers.
_wire_dump = ContextVar("wire_dump", default=False)


@pydantic_dataclass(frozen=True, slots=True)
class DecodedParamStruct:
    """Immutable, hashable wire-decoded parameter struct (sorted key-value pairs)."""

    fields: tuple[tuple[StrictStr, Hashable], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(sorted(self.fields)))

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> Any:
        return self.as_dict() if _wire_dump.get() else handler(self)

    def as_dict(self) -> dict[str, Hashable]:
        """Return a fresh dict copy of the decoded field values."""
        return dict(self.fields)

    def __getitem__(self, key: str) -> Hashable:
        for k, v in self.fields:
            if k == key:
                return v
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return any(k == key for k, _ in self.fields)


def canonical_structural_value(value: Any) -> Hashable:
    """Return a type- and signed-zero-preserving hashable key for IR params/NTTP values."""
    import dataclasses

    import numpy as np
    from pydantic import BaseModel

    if isinstance(value, (StructuralScalar, StructuralStruct)):
        return ("structural", value)
    if value is None:
        return ("none", None)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        return ("float", struct.pack(">d", float(value)))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, DecodedParamStruct):
        return (
            "decoded_struct",
            tuple((k, canonical_structural_value(v)) for k, v in value.fields),
        )
    if isinstance(value, BaseModel):
        return (
            "model",
            type(value),
            tuple(
                (name, canonical_structural_value(getattr(value, name)))
                for name in sorted(type(value).model_fields)
            ),
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            "dataclass",
            type(value),
            tuple(
                (f.name, canonical_structural_value(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            ),
        )
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple(
                sorted(
                    (canonical_structural_value(k), canonical_structural_value(v))
                    for k, v in value.items()
                )
            ),
        )
    if isinstance(value, tuple):
        return ("tuple", tuple(canonical_structural_value(v) for v in value))
    if isinstance(value, frozenset):
        return ("frozenset", frozenset(canonical_structural_value(v) for v in value))
    return (type(value), value)


@dataclass(frozen=True)
class NodeCall:
    """Immutable, hashable invocation of a registered C++ node definition.

    Port tuples are canonicalized in sorted order on construction, and structural
    equality/hashing preserves exact types and float bit patterns (including signed zero).
    """

    definition: str
    inputs: tuple[tuple[str, Link], ...] = ()
    tensor_inputs: tuple[tuple[str, TensorSpec], ...] = ()
    aggregate_inputs: tuple[tuple[str, tuple[Link, ...]], ...] = ()
    aggregate_tensor_inputs: tuple[tuple[str, tuple[TensorSpec, ...]], ...] = ()
    events: tuple[tuple[str, EventRef], ...] = ()
    tensor_events: tuple[tuple[str, EventTensorSpec], ...] = ()
    nttp_args: tuple[tuple[str, StructuralValue], ...] = ()
    params: Hashable | None = None
    map_variant: str | None = None

    def __post_init__(self) -> None:
        if self.params is not None:
            try:
                hash(self.params)
            except TypeError as exc:
                raise TypeError(
                    f"NodeCall params must be hashable, got unhashable {type(self.params).__name__}"
                ) from exc
        seen_nttp: set[str] = set()
        for k, v in self.nttp_args:
            if not isinstance(k, str) or not k:
                raise ValueError(
                    f"NodeCall nttp_args key on {self.definition!r} must be a non-empty string, "
                    f"got {k!r}"
                )
            if k in seen_nttp:
                raise ValueError(f"duplicate nttp_args key {k!r} on {self.definition!r}")
            seen_nttp.add(k)
            if not isinstance(v, (StructuralScalar, StructuralStruct)):
                raise TypeError(
                    f"NodeCall nttp_arg {k!r} on {self.definition!r} must be a StructuralValue "
                    f"(StructuralScalar or StructuralStruct), got {type(v).__name__}"
                )
        object.__setattr__(self, "inputs", tuple(sorted(self.inputs)))
        object.__setattr__(self, "tensor_inputs", tuple(sorted(self.tensor_inputs)))
        object.__setattr__(self, "aggregate_inputs", tuple(sorted(self.aggregate_inputs)))
        object.__setattr__(
            self, "aggregate_tensor_inputs", tuple(sorted(self.aggregate_tensor_inputs))
        )
        object.__setattr__(self, "events", tuple(sorted(self.events)))
        object.__setattr__(self, "tensor_events", tuple(sorted(self.tensor_events)))
        object.__setattr__(self, "nttp_args", tuple(sorted(self.nttp_args)))

    def _identity_key(self) -> tuple[Any, ...]:
        return (
            self.definition,
            self.inputs,
            self.tensor_inputs,
            self.aggregate_inputs,
            self.aggregate_tensor_inputs,
            self.events,
            self.tensor_events,
            self.nttp_args,
            canonical_structural_value(self.params) if self.params is not None else None,
            self.map_variant,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeCall):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        return hash(self._identity_key())


_CONSTANT_CPP_TYPES = {"F32": "float", "F64": "double"}


@dataclass(frozen=True)
class StructuralConstant:
    """A fixed scalar value on port ``output``, without a runtime parameter or method."""

    type: Literal["F32", "F64"]
    value: float

    def __post_init__(self) -> None:
        if self.type not in _CONSTANT_CPP_TYPES:
            raise ValueError(f"invalid structural constant type {self.type!r}")
        value = self.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("structural constant must be a finite float")
        # Going through binary64 can round a large integer onto a binary32 midpoint.
        # Round to the nearest 24-bit significand, breaking ties toward even.
        if self.type == "F32" and isinstance(value, int) and value.bit_length() > 53:
            step = 1 << (value.bit_length() - 24)
            q, r = divmod(value, step)
            if 2 * r > step or (2 * r == step and q % 2):
                q += 1
            value = q * step
        try:
            value = float(value)
            if self.type == "F32":
                value = struct.unpack(">f", struct.pack(">f", value))[0]
        except OverflowError as exc:
            raise ValueError(f"structural constant overflows {self.type}") from exc
        if not math.isfinite(value):
            raise ValueError("structural constant must be a finite float")
        object.__setattr__(self, "value", value)

    @property
    def cpp_type(self) -> str:
        return _CONSTANT_CPP_TYPES[self.type]

    def __hash__(self) -> int:
        return hash((self.type, self.value, math.copysign(1, self.value)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructuralConstant):
            return NotImplemented
        return (
            self.type == other.type
            and self.value == other.value
            and math.copysign(1, self.value) == math.copysign(1, other.value)
        )


@dataclass(frozen=True, init=False)
class FieldAccess:
    """Struct field projection (output port is always 'field')."""

    source: Link
    field_name: str
    field_type: ValueType

    def __init__(self, source: Link, field_name: str, field_type: ValueType | str) -> None:
        vt = coerce_value_type_input(field_type, context=f"FieldAccess.{field_name}")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "field_name", field_name)
        object.__setattr__(self, "field_type", vt)


@dataclass(frozen=True, init=False)
class TensorIndex:
    """Scalar element extraction from a tensor (output port is always 'element')."""

    source: TensorSpec
    indices: tuple[int, ...]
    element_type: ValueType

    def __init__(
        self, source: TensorSpec, indices: tuple[int, ...], element_type: ValueType | str
    ) -> None:
        if len(indices) != len(source.shape):
            raise ValueError(
                f"TensorIndex expected {len(source.shape)} indices, got {len(indices)}"
            )
        for axis, (idx, dim) in enumerate(zip(indices, source.shape, strict=True)):
            if isinstance(idx, bool) or not (0 <= idx < dim):
                raise IndexError(f"TensorIndex {idx} out of bounds for axis {axis} (size {dim})")
        vt = coerce_value_type_input(element_type, context="TensorIndex.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, init=False)
class TensorSlice:
    """Unified tensor slice node (planner classifies zero-copy view vs. materialized copy)."""

    source: TensorSpec
    dims: tuple[DimSpec, ...]
    output_shape: tuple[int, ...]
    element_type: ValueType

    def __init__(
        self,
        source: TensorSpec,
        dims: tuple[DimSpec, ...],
        output_shape: tuple[int, ...],
        element_type: ValueType | str,
    ) -> None:
        vt = coerce_value_type_input(element_type, context="TensorSlice.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "output_shape", output_shape)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, init=False)
class TensorGather:
    """Assemble scalars (column-major) into a dense tensor."""

    sources: tuple[Link, ...]
    shape: tuple[int, ...]
    element_type: ValueType

    def __init__(
        self,
        sources: tuple[Link, ...],
        shape: tuple[int, ...],
        element_type: ValueType | str,
    ) -> None:
        _validate_positive_shape(shape, context="TensorGather")
        expected = math.prod(shape)
        if len(sources) != expected:
            raise ValueError(
                f"TensorGather shape {shape} requires {expected} sources, got {len(sources)}"
            )
        vt = coerce_value_type_input(element_type, context="TensorGather.element_type")
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, init=False)
class TensorReshape:
    """Zero-copy reshape of a tensor preserving element count."""

    source: TensorSpec
    shape: tuple[int, ...]
    element_type: ValueType

    def __init__(
        self,
        source: TensorSpec,
        shape: tuple[int, ...],
        element_type: ValueType | str,
    ) -> None:
        _validate_positive_shape(shape, context="TensorReshape")
        if math.prod(shape) != math.prod(source.shape):
            raise ValueError(f"TensorReshape cannot reshape {source.shape} to {shape}")
        vt = coerce_value_type_input(element_type, context="TensorReshape.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "element_type", vt)


@dataclass(frozen=True, init=False)
class TensorTranspose:
    """Axis permutation view of a 2D tensor."""

    source: TensorSpec
    axes: tuple[int, int]
    output_shape: tuple[int, int]
    element_type: ValueType

    def __init__(
        self,
        source: TensorSpec,
        axes: tuple[int, int],
        output_shape: tuple[int, int],
        element_type: ValueType | str,
    ) -> None:
        if len(source.shape) != 2:
            raise ValueError(
                f"TensorTranspose requires a 2D source tensor, got shape {source.shape}"
            )
        if axes != (1, 0):
            raise ValueError(f"TensorTranspose axes must be (1, 0), got {axes}")
        vt = coerce_value_type_input(element_type, context="TensorTranspose.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "output_shape", output_shape)
        object.__setattr__(self, "element_type", vt)


type GraphNode = (
    NodeCall
    | StructuralConstant
    | FieldAccess
    | TensorIndex
    | TensorSlice
    | TensorGather
    | TensorReshape
    | TensorTranspose
)
