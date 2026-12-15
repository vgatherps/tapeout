"""Single source of truth for IR link traversal, NodeCall port buckets, and active methods."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass

from tapeout.ir.nodes import (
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
from tapeout.ir.refs import Endpoint, EventRef, Link
from tapeout.prep.errors import GraphValidationError
from tapeout.prep.registry import MethodSpec, NodeDef, PortKind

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
    wired_event_ports: frozenset[str]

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
    inputs = _collect_bucket(node.inputs, bucket_name="inputs", node_id=node_id)
    tensor_inputs = _collect_bucket(
        node.tensor_inputs, bucket_name="tensor_inputs", node_id=node_id
    )
    events = _collect_bucket(node.events, bucket_name="events", node_id=node_id)
    tensor_events = _collect_bucket(
        node.tensor_events, bucket_name="tensor_events", node_id=node_id
    )
    aggregate_inputs = _collect_bucket(
        node.aggregate_inputs, bucket_name="aggregate_inputs", node_id=node_id
    )
    aggregate_tensor_inputs = _collect_bucket(
        node.aggregate_tensor_inputs, bucket_name="aggregate_tensor_inputs", node_id=node_id
    )
    return NodeCallPortMaps(
        inputs=inputs,
        tensor_inputs=tensor_inputs,
        events=events,
        tensor_events=tensor_events,
        aggregate_inputs=aggregate_inputs,
        aggregate_tensor_inputs=aggregate_tensor_inputs,
        wired_event_ports=frozenset(events) | frozenset(tensor_events),
    )


def wired_event_ports(node: NodeCall) -> frozenset[str]:
    """Return the set of event port names wired on ``node``."""
    return frozenset(k for k, _ in node.events) | frozenset(k for k, _ in node.tensor_events)


def active_methods(node_def: NodeDef, node: NodeCall) -> tuple[MethodSpec, ...]:
    """Return every method emitted for ``node`` in declaration order.

    Single canonical active-method selection rule shared across validation, DCE, and
    call-graph lowering: ``init``, ``compute``, ``cleanup``, plus every ``event`` method
    whose ``event_port`` is wired on ``node``.
    """
    wired = wired_event_ports(node)
    return tuple(
        m
        for m in node_def.methods
        if m.kind != "event" or (m.event_port is not None and m.event_port in wired)
    )


def readable_output_methods(node_def: NodeDef, node: NodeCall) -> tuple[MethodSpec, ...]:
    """Active methods whose outputs are readable by downstream nodes (excludes ``cleanup``)."""
    return tuple(m for m in active_methods(node_def, node) if m.kind != "cleanup")


def runtime_event_methods(node_def: NodeDef, node: NodeCall) -> tuple[MethodSpec, ...]:
    """Active methods that may fire runtime events (``compute`` and wired ``event`` handlers)."""
    return tuple(m for m in active_methods(node_def, node) if m.kind in ("compute", "event"))


def active_read_ports(node_def: NodeDef, node: NodeCall) -> frozenset[str]:
    """Return all non-param read port names referenced by active methods of ``node``."""
    return frozenset(
        port.name
        for method in active_methods(node_def, node)
        for port in method.ports
        if port.access == "read" and not port.is_param
    )


def iter_node_call_links(
    node: NodeCall,
    *,
    allowed_ports: Collection[str] | None = None,
) -> Iterator[Link]:
    """Yield every ``Link`` wired into ``node`` (optionally filtered to ``allowed_ports``)."""
    for port_name, link in node.inputs:
        if allowed_ports is None or port_name in allowed_ports:
            yield link
    for port_name, tspec in node.tensor_inputs:
        if (allowed_ports is None or port_name in allowed_ports) and isinstance(tspec, TensorSpec):
            yield tspec.ref
    for port_name, links in node.aggregate_inputs:
        if allowed_ports is None or port_name in allowed_ports:
            yield from links
    for port_name, tspecs in node.aggregate_tensor_inputs:
        if allowed_ports is None or port_name in allowed_ports:
            for tspec in tspecs:
                if isinstance(tspec, TensorSpec):
                    yield tspec.ref
    for port_name, ev in node.events:
        if allowed_ports is None or port_name in allowed_ports:
            yield ev
    for port_name, tev in node.tensor_events:
        if (allowed_ports is None or port_name in allowed_ports) and isinstance(
            tev, EventTensorSpec
        ):
            yield tev.ref


def iter_node_links(
    node: GraphNode,
    *,
    allowed_ports: Collection[str] | None = None,
) -> Iterator[Link]:
    """Yield every ``Link`` referenced by ``node`` in deterministic order."""
    if isinstance(node, NodeCall):
        yield from iter_node_call_links(node, allowed_ports=allowed_ports)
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
