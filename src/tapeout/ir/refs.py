"""Immutable edge references shared uniformly by scalars, structs, and tensors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutputRef:
    """Reference to a node's output port."""

    node_id: int
    port: str


@dataclass(frozen=True)
class ExternalRef:
    """Reference to a graph external input (all externals carry an associated event)."""

    name: str


type Endpoint = OutputRef | ExternalRef


def _require_endpoint(ref: object, context: str) -> None:
    if not isinstance(ref, (OutputRef, ExternalRef)):
        raise TypeError(f"{context} requires an Endpoint, got {type(ref).__name__}")


@dataclass(frozen=True)
class EventRef:
    """Reference to a triggered edge: a trigger source paired with a data source.

    - Native node event: ``trigger=OutputRef(n, e)``, ``data=OutputRef(n, e)``
    - External input: ``trigger=ExternalRef(name)``, ``data=ExternalRef(name)``
    - Linked event (``x.trigger_like(ev)``): ``trigger=ev.trigger``, ``data=x.data``
    """

    trigger: Endpoint
    data: Endpoint

    def __post_init__(self) -> None:
        _require_endpoint(self.trigger, "EventRef.trigger")
        _require_endpoint(self.data, "EventRef.data")


type Link = Endpoint | EventRef


def invalid_node_id_message(value: object) -> str:
    """Bound integer diagnostics so Python's decimal digit limit cannot mask the error."""
    if isinstance(value, int) and value.bit_length() > 256:
        detail = f"a {value.bit_length()}-bit integer"
    else:
        detail = repr(value)
    return f"node IDs must be unsigned 64-bit integers, not bools, got {detail}"


def data_node_id(ref: Link) -> int | None:
    """Return the producing node_id for a ref, or None for externals."""
    if isinstance(ref, OutputRef):
        return ref.node_id
    if isinstance(ref, EventRef) and isinstance(ref.data, OutputRef):
        return ref.data.node_id
    return None


def data_of(ref: Link) -> Endpoint:
    """Return the underlying data endpoint of any link."""
    if isinstance(ref, EventRef):
        return ref.data
    return ref
