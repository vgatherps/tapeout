"""Single source of truth for IR link traversal and NodeCall port buckets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod

import numpy as np
from numpy.typing import NDArray

from tapeout.ir.nodes import (
    DimIndex,
    EventTensorSpec,
    FieldAccess,
    GraphNode,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, Link, OutputRef
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import PortKind

# Canonical mapping from NodeCall wiring bucket attribute name to expected registry PortKind.
NODE_CALL_BUCKETS: tuple[tuple[str, PortKind], ...] = (
    ("inputs", "scalar"),
    ("tensor_inputs", "tensor"),
    ("events", "event_payload"),
    ("tensor_events", "event_tensor_payload"),
    ("aggregate_inputs", "aggregate_scalar"),
    ("aggregate_tensor_inputs", "aggregate_tensor"),
)


@dataclass(frozen=True, slots=True)
class NodeCallPortMaps:
    """Pre-indexed 6-bucket port maps built once per ``NodeCall``."""

    inputs: Mapping[str, Endpoint]
    tensor_inputs: Mapping[str, TensorSpec]
    events: Mapping[str, EventRef]
    tensor_events: Mapping[str, EventTensorSpec]
    aggregate_inputs: Mapping[str, tuple[Endpoint, ...]]
    aggregate_tensor_inputs: Mapping[str, tuple[TensorSpec, ...]]

    def bucket_specs(self) -> tuple[tuple[str, PortKind, Mapping[str, object]], ...]:
        return (
            ("inputs", "scalar", self.inputs),
            ("tensor_inputs", "tensor", self.tensor_inputs),
            ("events", "event_payload", self.events),
            ("tensor_events", "event_tensor_payload", self.tensor_events),
            ("aggregate_inputs", "aggregate_scalar", self.aggregate_inputs),
            ("aggregate_tensor_inputs", "aggregate_tensor", self.aggregate_tensor_inputs),
        )


def _collect_bucket[T](
    entries: tuple[tuple[str, T], ...],
    *,
    bucket_name: str,
    node_id: int | None,
) -> dict[str, T]:
    result: dict[str, T] = {}
    for port_name, value in entries:
        if port_name in result:
            raise GraphValidationError(
                f"duplicate wiring for port {port_name!r} in {bucket_name}",
                node_id=node_id,
                port=port_name,
            )
        result[port_name] = value
    return result


def node_call_port_maps(node: NodeCall, *, node_id: int | None = None) -> NodeCallPortMaps:
    """Build all 6 port maps for ``node`` once, rejecting duplicate port names per bucket."""
    return NodeCallPortMaps(
        inputs=_collect_bucket(node.inputs, bucket_name="inputs", node_id=node_id),
        tensor_inputs=_collect_bucket(
            node.tensor_inputs, bucket_name="tensor_inputs", node_id=node_id
        ),
        events=_collect_bucket(node.events, bucket_name="events", node_id=node_id),
        tensor_events=_collect_bucket(
            node.tensor_events, bucket_name="tensor_events", node_id=node_id
        ),
        aggregate_inputs=_collect_bucket(
            node.aggregate_inputs, bucket_name="aggregate_inputs", node_id=node_id
        ),
        aggregate_tensor_inputs=_collect_bucket(
            node.aggregate_tensor_inputs, bucket_name="aggregate_tensor_inputs", node_id=node_id
        ),
    )


def column_major_index(indices: tuple[int, ...], shape: tuple[int, ...]) -> int:
    return indices[0] if len(indices) == 1 else indices[0] + indices[1] * shape[0]


@dataclass(frozen=True, slots=True)
class TensorView:
    source: Endpoint
    transforms: tuple[TensorSlice | TensorTranspose | TensorReshape, ...]
    has_slice: bool

    def source_index(self, index: TensorIndex) -> int:
        """Map a flat index back to storage. Reshaping preserves column-major offsets."""
        flat = column_major_index(index.indices, index.source.shape)
        for view in self.transforms:
            if isinstance(view, TensorReshape):
                continue
            rows = view.output_shape[0]
            if isinstance(view, TensorTranspose):
                flat = flat // rows + (flat % rows) * view.source.shape[0]
            else:
                selected = iter(
                    (flat,) if len(view.output_shape) == 1 else (flat % rows, flat // rows)
                )
                indices = tuple(
                    d.index if isinstance(d, DimIndex) else d.start + d.step * next(selected)
                    for d in view.dims
                )
                flat = column_major_index(indices, view.source.shape)
        return flat

    def source_indices(self) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Return the root and the selected storage indices in column-major order."""
        shape = self.transforms[-1].source.shape
        storage = np.arange(prod(shape), dtype=np.intp)
        indices = storage.reshape(shape, order="F")
        for view in reversed(self.transforms):
            if isinstance(view, TensorReshape):
                indices = indices.reshape(view.shape, order="F")
            elif isinstance(view, TensorTranspose):
                indices = indices.T
            else:
                indices = indices[tuple(
                    d.index if isinstance(d, DimIndex) else slice(d.start, d.stop, d.step)
                    for d in view.dims
                )]
        return storage, indices.ravel(order="F")

    def contiguous_offset(self) -> int | None:
        """Return the first storage index if the view occupies consecutive elements."""
        if not self.transforms:
            return 0
        storage, flat = self.source_indices()
        start = int(flat[0])
        return start if np.array_equal(flat, storage[start:start + flat.size]) else None


def tensor_view(nodes: Mapping[int, GraphNode], ep: Endpoint) -> TensorView:
    """Collect the transforms shared by every index into this tensor."""
    transforms: list[TensorSlice | TensorTranspose | TensorReshape] = []
    has_slice = False
    while isinstance(ep, OutputRef):
        node = nodes[ep.node_id]
        if not isinstance(node, (TensorSlice, TensorReshape, TensorTranspose)):
            break
        has_slice = has_slice or isinstance(node, TensorSlice)
        transforms.append(node)
        ep = node.source.ref
    return TensorView(ep, tuple(transforms), has_slice)


def iter_node_call_links(
    node: NodeCall, ports: frozenset[str] | None = None
) -> Iterator[Link]:
    """Yield wired links in deterministic order, optionally for one method's read ports."""
    for name, link in node.inputs:
        if ports is None or name in ports:
            yield link
    for name, tspec in node.tensor_inputs:
        if ports is None or name in ports:
            yield tspec.ref
    for name, links in node.aggregate_inputs:
        if ports is None or name in ports:
            yield from links
    for name, tspecs in node.aggregate_tensor_inputs:
        if ports is None or name in ports:
            for tspec in tspecs:
                yield tspec.ref
    for name, ev in node.events:
        if ports is None or name in ports:
            yield ev
    for name, tev in node.tensor_events:
        if ports is None or name in ports:
            yield tev.ref


def transparent_sources(node: GraphNode) -> tuple[Endpoint, ...]:
    """Return the data sources of a view or gather."""
    assert not isinstance(node, NodeCall)
    if isinstance(node, TensorGather):
        return node.sources
    if isinstance(node, FieldAccess):
        return (node.source,)
    return (node.source.ref,)


def iter_node_links(node: GraphNode) -> Iterator[Link]:
    """Yield every ``Link`` referenced by ``node`` in deterministic order."""
    if isinstance(node, NodeCall):
        yield from iter_node_call_links(node)
    else:
        yield from transparent_sources(node)


def iter_link_endpoints(link: Link) -> Iterator[Endpoint]:
    """Yield all raw ``Endpoint``s referenced by ``link`` (trigger and data for ``EventRef``)."""
    if isinstance(link, EventRef):
        yield link.trigger
        yield link.data
    else:
        yield link
