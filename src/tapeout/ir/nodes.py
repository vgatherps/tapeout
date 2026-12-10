"""Immutable Graph IR node definitions (zero Pydantic overhead during graph construction)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from tapeout.ir.refs import EventRef, Link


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
    """Graph external input declaration (every external carries an associated event)."""

    name: str
    kind: Literal["scalar", "tensor"]
    type_name: str
    shape: tuple[int, ...] | None = None
    default_json: Any = None


@dataclass(frozen=True)
class OutputDecl:
    """Registered named graph output declaration."""

    name: str
    ref: Link
    type_name: str
    shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class NodeCall:
    """Invocation of a registered C++ node definition."""

    definition: str
    inputs: tuple[tuple[str, Link], ...] = ()
    tensor_inputs: tuple[tuple[str, TensorSpec], ...] = ()
    aggregate_inputs: tuple[tuple[str, tuple[Link, ...]], ...] = ()
    aggregate_tensor_inputs: tuple[tuple[str, tuple[TensorSpec, ...]], ...] = ()
    events: tuple[tuple[str, EventRef], ...] = ()
    tensor_events: tuple[tuple[str, EventTensorSpec], ...] = ()
    nttp_args: tuple[tuple[str, Any], ...] = ()
    params_json: Any = None
    map_variant: str | None = None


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


@dataclass(frozen=True)
class TensorReshape:
    """Zero-copy reshape of a tensor preserving element count."""

    source: TensorSpec
    shape: tuple[int, ...]
    element_type: str


@dataclass(frozen=True)
class TensorTranspose:
    """Axis permutation view of a 2D tensor."""

    source: TensorSpec
    axes: tuple[int, int]
    output_shape: tuple[int, int]
    element_type: str


type GraphNode = (
    NodeCall
    | FieldAccess
    | TensorIndex
    | TensorSlice
    | TensorGather
    | TensorReshape
    | TensorTranspose
)
