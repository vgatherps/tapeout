"""Immutable edge bindings: External < Event < Value.

- ``Value``: any graph edge (plain node output, event, or external).
- ``Event``: any edge carrying an event trigger (event output, ``trigger_like``, or external).
- ``External``: specifically a graph external input (all externals carry an event trigger).

Because ``L`` is covariant on ``Edge[L]``, ``Scalar[L]``, and ``Tensor[Elem, Shape, L]`` with
default ``Value``:
- ``F64`` (i.e. ``F64[Value]``) accepts plain outputs, events, and externals transparently.
- ``F64[Event]`` accepts events and externals while statically rejecting plain outputs.
- ``F64[External]`` accepts only external inputs (e.g. for ``add_trigger_group``).
"""

from __future__ import annotations

from dataclasses import dataclass

from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link


@dataclass(frozen=True, slots=True)
class Value:
    """Plain data has no trigger."""

    def _link(self, data: Endpoint) -> Link:
        return data


PLAIN = Value()


@dataclass(frozen=True, slots=True)
class Event(Value):
    """An event can sample any payload on the same graph."""

    trigger: Endpoint

    def _link(self, data: Endpoint) -> EventRef:
        return EventRef(self.trigger, data)


@dataclass(frozen=True, slots=True)
class External(Event):
    """A declaration supplies the endpoint used for both payload and trigger."""

    trigger: ExternalRef
