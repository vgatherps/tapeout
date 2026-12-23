"""Adapt a scalar node's ports to one elementwise tensor call."""

from collections.abc import Collection

from tapeout.registry.schema import NodeSpec, PortSpec


def map_error(node: NodeSpec) -> str | None:
    """Return the reason a node cannot be mapped, or None if it can."""
    has_input = has_output = False
    for method in node.methods:
        if method.kind == "cleanup":
            return "cleanup methods cannot be mapped"
        for port in method.ports:
            if port.is_param:
                continue
            if port.is_aggregate or port.is_tensor:
                return f"port {port.name!r} must be scalar, got {port.kind}"
            if port.access == "read":
                has_input = True
            elif port.is_event:
                return f"event output {port.name!r} cannot be mapped"
            elif port.immutable:
                return f"ConstOut {port.name!r} cannot be mapped"
            else:
                has_output = True
    if not has_input:
        return "mapping requires at least one input"
    if not has_output:
        return "mapping requires at least one output"
    return None


def mapped_node_spec(
    node: NodeSpec, shape: tuple[int, ...], tensor_ports: Collection[str]
) -> NodeSpec:
    """Lift the selected inputs and all outputs of a mappable scalar definition."""
    def lift(port: PortSpec) -> PortSpec:
        if port.is_param or (port.access == "read" and port.name not in tensor_ports):
            return port
        kind = "event_tensor_payload" if port.is_event else "tensor"
        return port.model_copy(update={"kind": kind, "dims": shape})

    methods = tuple(
        method.model_copy(update={"ports": tuple(map(lift, method.ports))})
        for method in node.methods
    )
    return node.model_copy(update={"methods": methods})
