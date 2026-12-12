"""Covariant link-kind marker hierarchy: External < Event < Value.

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


class Value:
    """Base link kind: any readable graph value edge."""


class Event(Value):
    """Event link kind: an edge that carries a trigger alongside its value."""


class External(Event):
    """External link kind: a graph external input (always carries an event trigger)."""
