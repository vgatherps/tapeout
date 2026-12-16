"""Single source of truth for IR link traversal and NodeCall port buckets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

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
from tapeout.ir.refs import Endpoint, EventRef, Link, OutputRef, data_of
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

    inputs: Mapping[str, Link]
    tensor_inputs: Mapping[str, TensorSpec]
    events: Mapping[str, EventRef]
    tensor_events: Mapping[str, EventTensorSpec]
    aggregate_inputs: Mapping[str, tuple[Link, ...]]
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


def resolve_view_source(
    nodes: Mapping[int, GraphNode], ep: Endpoint
) -> tuple[Endpoint, int | None, list[Endpoint]]:
    """Trace a read to its source, selected gather slot (if any), and view triggers."""
    triggers: list[Endpoint] = []
    indices: tuple[int, ...] = ()
    while isinstance(ep, OutputRef):
        node = nodes[ep.node_id]
        if isinstance(node, FieldAccess):
            link = node.source
        elif isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
            link = node.source.ref
            if isinstance(node, TensorIndex):
                indices = node.indices
            elif indices:
                if isinstance(node, TensorSlice):
                    selected = iter(indices)
                    indices = tuple(
                        d.index if isinstance(d, DimIndex) else d.start + d.step * next(selected)
                        for d in node.dims
                    )
                elif isinstance(node, TensorTranspose):
                    indices = indices[::-1]
                else:
                    flat = column_major_index(indices, node.shape)
                    shape = node.source.shape
                    indices = (flat,) if len(shape) == 1 else (flat % shape[0], flat // shape[0])
        elif isinstance(node, TensorGather) and indices:
            return ep, column_major_index(indices, node.shape), triggers
        else:
            break
        if isinstance(link, EventRef):
            triggers.append(link.trigger)
        ep = data_of(link)
    return ep, None, triggers


def iter_node_call_links(
    node: NodeCall, ports: frozenset[str] | None = None
) -> Iterator[Link]:
    """Yield wired links in deterministic order, optionally for one method's read ports."""
    for name, link in node.inputs:
        if ports is None or name in ports:
            yield link
    for name, tspec in node.tensor_inputs:
        if (ports is None or name in ports) and isinstance(tspec, TensorSpec):
            yield tspec.ref
    for name, links in node.aggregate_inputs:
        if ports is None or name in ports:
            yield from links
    for name, tspecs in node.aggregate_tensor_inputs:
        if ports is None or name in ports:
            for tspec in tspecs:
                if isinstance(tspec, TensorSpec):
                    yield tspec.ref
    for name, ev in node.events:
        if ports is None or name in ports:
            yield ev
    for name, tev in node.tensor_events:
        if (ports is None or name in ports) and isinstance(tev, EventTensorSpec):
            yield tev.ref


def iter_node_links(node: GraphNode) -> Iterator[Link]:
    """Yield every ``Link`` referenced by ``node`` in deterministic order."""
    if isinstance(node, NodeCall):
        yield from iter_node_call_links(node)
    elif isinstance(node, FieldAccess):
        yield node.source
    elif isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        yield node.source.ref
    elif isinstance(node, TensorGather):
        yield from node.sources


def iter_link_endpoints(link: Link) -> Iterator[Endpoint]:
    """Yield all raw ``Endpoint``s referenced by ``link`` (trigger and data for ``EventRef``)."""
    if isinstance(link, EventRef):
        yield link.trigger
        yield link.data
    else:
        yield link
