"""Immutable, natively hashable Graph IR node definitions."""

from __future__ import annotations

import math
import struct
from collections.abc import Hashable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass

from pydantic import SerializerFunctionWrapHandler, StrictStr, model_serializer
from pydantic.dataclasses import dataclass as pydantic_dataclass

from tapeout.ir.refs import Endpoint, EventRef, Link, _require_endpoint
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
    """A tensor data endpoint paired with its concrete static shape."""

    ref: Endpoint
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_endpoint(self.ref, "TensorSpec.ref")
        _validate_positive_shape(self.shape, context="TensorSpec")


def _require_tensor_spec(source: object, context: str) -> None:
    if not isinstance(source, TensorSpec):
        raise TypeError(f"{context} requires a TensorSpec, got {type(source).__name__}")


@dataclass(frozen=True)
class EventTensorSpec:
    """A triggered tensor edge reference paired with its concrete static shape."""

    ref: EventRef
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.ref, EventRef):
            raise TypeError(
                f"EventTensorSpec.ref requires an EventRef, got {type(self.ref).__name__}"
            )
        _validate_positive_shape(self.shape, context="EventTensorSpec")


def _require_coordinate(value: int, context: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be an int (not bool), got {type(value).__name__}")


@dataclass(frozen=True)
class DimIndex:
    """Selects a single index along an axis (removes that axis)."""

    index: int

    def __post_init__(self) -> None:
        _require_coordinate(self.index, "DimIndex.index")


@dataclass(frozen=True)
class DimRange:
    """Selects a half-open slice [start, stop) with positive step along an axis."""

    start: int
    stop: int
    step: int = 1

    def __post_init__(self) -> None:
        _require_coordinate(self.start, "DimRange.start")
        _require_coordinate(self.stop, "DimRange.stop")
        _require_coordinate(self.step, "DimRange.step")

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


@dataclass(frozen=True, slots=True)
class TriggerGroupDecl:
    name: str
    externals: tuple[str, ...]
    slow: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.slow, bool):
            raise ValueError(f"trigger group {self.name!r}: slow must be a bool")

    def validate(self, externals: Mapping[str, ExternalDecl]) -> None:
        group = f"trigger group {self.name!r}"
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"{group}: name must be a non-empty string")
        if self.name.startswith("__timer__"):
            raise ValueError(f"{group} uses reserved prefix '__timer__'")
        seen: set[str] = set()
        for name in self.externals:
            if not isinstance(name, str) or not name:
                raise ValueError(f"{group}: external name must be a non-empty string")
            if name in seen:
                raise ValueError(f"{group} lists duplicate external {name!r}")
            if name not in externals:
                raise ValueError(f"{group} references unknown external {name!r}")
            seen.add(name)
        if self.name == "all":
            if not self.slow:
                raise ValueError(f"{group} is reserved for the default group; use slow=True")
            if seen and len(seen) != len(externals):
                raise ValueError(f"{group} must list no externals or all of them")
        elif not seen:
            raise ValueError(f"{group} must contain at least one external")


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
        if not isinstance(ref, EventRef):
            _require_endpoint(ref, "OutputDecl.ref")
        vt = coerce_value_type_input(type_name, context=f"output {name!r}")
        if shape is not None:
            _validate_positive_shape(shape, context=f"output {name!r}")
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
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> object:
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


def canonical_structural_value(value: object) -> Hashable:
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


def _canonical_output_shapes(
    definition: str, shapes: tuple[tuple[str, tuple[int, ...]], ...]
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    seen: set[str] = set()
    for name, shape in shapes:
        if not isinstance(name, str) or not name:
            raise ValueError(f"output shape key on {definition!r} must be a non-empty string")
        if name in seen:
            raise ValueError(f"duplicate output shape for {name!r} on {definition!r}")
        seen.add(name)
        if not isinstance(shape, tuple):
            raise TypeError(f"output shape for {name!r} must be a tuple")
        _validate_positive_shape(shape, context=f"{definition}.{name}")
    return tuple(sorted(shapes))


@dataclass(frozen=True)
class PerElement:
    values: object

    def check_shape(self, node: str, shape: tuple[int, ...] | None) -> None:
        if shape is None:
            raise ValueError(f"{node}: per_element params need .map()")
        if not isinstance(self.values, tuple):
            raise TypeError(f"{node}: per_element params must be tuples")
        actual: tuple[int, ...] = (len(self.values),)
        if len(shape) == 2:
            for row in self.values:
                if not isinstance(row, tuple):
                    raise TypeError(f"{node}: per_element rows must be tuples")
                actual = (len(self.values), len(row))
                if len(row) != shape[1]:
                    break
        if actual != shape:
            raise ValueError(
                f"{node}: per_element params have shape {actual}, "
                f"but the mapped inputs have shape {shape}"
            )


def per_element(values: object) -> PerElement:
    """Give each element of a mapped node its own parameter, in input shape order."""
    return PerElement(values)


@dataclass(frozen=True)
class NodeCall:
    """Immutable, hashable invocation of a registered C++ node definition.

    Port tuples are canonicalized in sorted order on construction, and structural
    equality/hashing preserves exact types and float bit patterns (including signed zero).
    """

    definition: str
    inputs: tuple[tuple[str, Endpoint], ...] = ()
    tensor_inputs: tuple[tuple[str, TensorSpec], ...] = ()
    aggregate_inputs: tuple[tuple[str, tuple[Endpoint, ...]], ...] = ()
    aggregate_tensor_inputs: tuple[tuple[str, tuple[TensorSpec, ...]], ...] = ()
    events: tuple[tuple[str, EventRef], ...] = ()
    tensor_events: tuple[tuple[str, EventTensorSpec], ...] = ()
    nttp_args: tuple[tuple[str, StructuralValue], ...] = ()
    params: Hashable | None = None
    map_shape: tuple[int, ...] | None = None
    output_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    map_expr: int | None = None

    def __post_init__(self) -> None:
        for name, ref in self.inputs:
            _require_endpoint(ref, name)
        for name, spec in self.tensor_inputs:
            _require_tensor_spec(spec, name)
        for name, refs in self.aggregate_inputs:
            for ref in refs:
                _require_endpoint(ref, name)
        for name, specs in self.aggregate_tensor_inputs:
            for spec in specs:
                _require_tensor_spec(spec, name)
        for name, event in self.events:
            if not isinstance(event, EventRef):
                raise TypeError(f"event port {name!r} on {self.definition!r} requires an EventRef")
        for name, tensor_event in self.tensor_events:
            if not isinstance(tensor_event, EventTensorSpec):
                raise TypeError(
                    f"event port {name!r} on {self.definition!r} requires an EventTensorSpec"
                )
        if self.map_shape is not None:
            if not isinstance(self.map_shape, tuple):
                raise TypeError(f"{self.definition} map_shape must be a tuple")
            _validate_positive_shape(self.map_shape, context=f"{self.definition} map_shape")
        if self.map_expr is not None and (type(self.map_expr) is not int or self.map_expr < 0):
            raise TypeError(f"{self.definition} map_expr must be a non-negative int")
        if isinstance(self.params, PerElement):
            self.params.check_shape(self.definition, self.map_shape)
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
        if self.output_shapes:
            shapes = _canonical_output_shapes(self.definition, self.output_shapes)
            object.__setattr__(self, "output_shapes", shapes)
        object.__setattr__(self, "inputs", tuple(sorted(self.inputs)))
        object.__setattr__(self, "tensor_inputs", tuple(sorted(self.tensor_inputs)))
        object.__setattr__(self, "aggregate_inputs", tuple(sorted(self.aggregate_inputs)))
        object.__setattr__(
            self, "aggregate_tensor_inputs", tuple(sorted(self.aggregate_tensor_inputs))
        )
        object.__setattr__(self, "events", tuple(sorted(self.events)))
        object.__setattr__(self, "tensor_events", tuple(sorted(self.tensor_events)))
        object.__setattr__(self, "nttp_args", tuple(sorted(self.nttp_args)))

    def _identity_key(self) -> tuple[Hashable, ...]:
        return (
            self.definition,
            self.inputs,
            self.tensor_inputs,
            self.aggregate_inputs,
            self.aggregate_tensor_inputs,
            self.events,
            self.tensor_events,
            self.output_shapes,
            self.nttp_args,
            canonical_structural_value(self.params) if self.params is not None else None,
            self.map_shape,
            self.map_expr,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NodeCall):
            return NotImplemented
        return self._identity_key() == other._identity_key()

    def __hash__(self) -> int:
        return hash(self._identity_key())


@dataclass(frozen=True, init=False)
class FieldAccess:
    """Struct field projection (output port is always 'field')."""

    source: Endpoint
    field_name: str
    field_type: ValueType

    def __init__(self, source: Endpoint, field_name: str, field_type: ValueType | str) -> None:
        _require_endpoint(source, "FieldAccess.source")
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
        _require_tensor_spec(source, "TensorIndex.source")
        if len(indices) != len(source.shape):
            raise ValueError(
                f"TensorIndex expected {len(source.shape)} indices, got {len(indices)}"
            )
        for axis, (idx, dim) in enumerate(zip(indices, source.shape, strict=True)):
            _require_coordinate(idx, "TensorIndex index")
            if not (0 <= idx < dim):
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
        _require_tensor_spec(source, "TensorSlice.source")
        _validate_positive_shape(output_shape, context="TensorSlice output")
        vt = coerce_value_type_input(element_type, context="TensorSlice.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "output_shape", output_shape)
        object.__setattr__(self, "element_type", vt)


type GatherSource = Endpoint | TensorIndex


@dataclass(frozen=True, init=False)
class TensorGather:
    """Assemble scalars (column-major) into a dense tensor."""

    sources: tuple[GatherSource, ...]
    shape: tuple[int, ...]
    element_type: ValueType

    def __init__(
        self,
        sources: tuple[GatherSource, ...],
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
        for i, source in enumerate(sources):
            if isinstance(source, TensorIndex):
                if source.element_type != vt:
                    raise ValueError(
                        f"TensorGather source {i} has element type "
                        f"{source.element_type.format_display()}, expected {vt.format_display()}"
                    )
            else:
                _require_endpoint(source, "TensorGather source")
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "element_type", vt)

    def _iter_endpoints(self) -> Iterator[Endpoint]:
        for source in self.sources:
            yield source.source.ref if isinstance(source, TensorIndex) else source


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
        _require_tensor_spec(source, "TensorReshape.source")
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
        _require_tensor_spec(source, "TensorTranspose.source")
        if len(source.shape) != 2:
            raise ValueError(
                f"TensorTranspose requires a 2D source tensor, got shape {source.shape}"
            )
        for axis in axes:
            _require_coordinate(axis, "TensorTranspose axis")
        if axes != (1, 0):
            raise ValueError(f"TensorTranspose axes must be (1, 0), got {axes}")
        _validate_positive_shape(output_shape, context="TensorTranspose output")
        vt = coerce_value_type_input(element_type, context="TensorTranspose.element_type")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "output_shape", output_shape)
        object.__setattr__(self, "element_type", vt)


type GraphNode = (
    NodeCall
    | FieldAccess
    | TensorIndex
    | TensorSlice
    | TensorGather
    | TensorReshape
    | TensorTranspose
)
