"""Immutable, natively hashable Graph IR node definitions."""

from __future__ import annotations

import math
import struct
from collections.abc import Hashable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import SerializerFunctionWrapHandler, StrictStr, model_serializer
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tapeout.ir.refs import EventRef, Link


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


@dataclass(frozen=True)
class ExternalDecl:
    """Graph external input declaration (scalar when ``shape is None``, tensor otherwise)."""

    name: str
    type_name: str
    shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("external name must be non-empty")
        if self.shape is not None:
            _validate_positive_shape(self.shape, context=f"external {self.name!r}")

    @property
    def is_tensor(self) -> bool:
        return self.shape is not None


@dataclass(frozen=True)
class OutputDecl:
    """Registered named graph output declaration."""

    name: str
    ref: Link
    type_name: str
    shape: tuple[int, ...] | None = None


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


@dataclass(frozen=True)
class NodeCall:
    """Immutable, hashable invocation of a registered C++ node definition.

    Port tuples are canonicalized in sorted order on construction so structurally
    identical calls hash and compare equal directly without custom dedup keys.
    """

    definition: str
    inputs: tuple[tuple[str, Link], ...] = ()
    tensor_inputs: tuple[tuple[str, TensorSpec], ...] = ()
    aggregate_inputs: tuple[tuple[str, tuple[Link, ...]], ...] = ()
    aggregate_tensor_inputs: tuple[tuple[str, tuple[TensorSpec, ...]], ...] = ()
    events: tuple[tuple[str, EventRef], ...] = ()
    tensor_events: tuple[tuple[str, EventTensorSpec], ...] = ()
    nttp_args: tuple[tuple[str, Hashable], ...] = ()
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
        for k, v in self.nttp_args:
            try:
                hash(v)
            except TypeError as exc:
                raise TypeError(
                    f"NodeCall nttp_arg {k!r} must be hashable, got unhashable {type(v).__name__}"
                ) from exc
        object.__setattr__(self, "inputs", tuple(sorted(self.inputs)))
        object.__setattr__(self, "tensor_inputs", tuple(sorted(self.tensor_inputs)))
        object.__setattr__(self, "aggregate_inputs", tuple(sorted(self.aggregate_inputs)))
        object.__setattr__(
            self, "aggregate_tensor_inputs", tuple(sorted(self.aggregate_tensor_inputs))
        )
        object.__setattr__(self, "events", tuple(sorted(self.events)))
        object.__setattr__(self, "tensor_events", tuple(sorted(self.tensor_events)))
        object.__setattr__(self, "nttp_args", tuple(sorted(self.nttp_args)))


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


@dataclass(frozen=True)
class FieldAccess:
    """Struct field projection (output port is always 'field')."""

    source: Link
    field_name: str
    field_type: str


@dataclass(frozen=True)
class TensorIndex:
    """Scalar element extraction from a tensor (output port is always 'element')."""

    source: TensorSpec
    indices: tuple[int, ...]
    element_type: str

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.source.shape):
            raise ValueError(
                f"TensorIndex expected {len(self.source.shape)} indices, got {len(self.indices)}"
            )
        for axis, (idx, dim) in enumerate(zip(self.indices, self.source.shape, strict=True)):
            if isinstance(idx, bool) or not (0 <= idx < dim):
                raise IndexError(f"TensorIndex {idx} out of bounds for axis {axis} (size {dim})")


@dataclass(frozen=True)
class TensorSlice:
    """Unified tensor slice node (planner classifies zero-copy view vs. materialized copy)."""

    source: TensorSpec
    dims: tuple[DimSpec, ...]
    output_shape: tuple[int, ...]
    element_type: str


@dataclass(frozen=True)
class TensorGather:
    """Assemble scalars (column-major) into a dense tensor."""

    sources: tuple[Link, ...]
    shape: tuple[int, ...]
    element_type: str

    def __post_init__(self) -> None:
        _validate_positive_shape(self.shape, context="TensorGather")
        expected = math.prod(self.shape)
        if len(self.sources) != expected:
            raise ValueError(
                f"TensorGather shape {self.shape} requires {expected} sources, "
                f"got {len(self.sources)}"
            )


@dataclass(frozen=True)
class TensorReshape:
    """Zero-copy reshape of a tensor preserving element count."""

    source: TensorSpec
    shape: tuple[int, ...]
    element_type: str

    def __post_init__(self) -> None:
        _validate_positive_shape(self.shape, context="TensorReshape")
        if math.prod(self.shape) != math.prod(self.source.shape):
            raise ValueError(
                f"TensorReshape cannot reshape {self.source.shape} to {self.shape}"
            )


@dataclass(frozen=True)
class TensorTranspose:
    """Axis permutation view of a 2D tensor."""

    source: TensorSpec
    axes: tuple[int, int]
    output_shape: tuple[int, int]
    element_type: str

    def __post_init__(self) -> None:
        if len(self.source.shape) != 2:
            raise ValueError(
                f"TensorTranspose requires a 2D source tensor, got shape {self.source.shape}"
            )
        if self.axes != (1, 0):
            raise ValueError(f"TensorTranspose axes must be (1, 0), got {self.axes}")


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
