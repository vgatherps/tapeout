"""Tapeout: typed Python signal graph frontend for C++20 AOT compilation."""

from tapeout.ir import (
    EventRef,
    ExternalDecl,
    ExternalRef,
    Graph,
    Link,
    NodeCall,
    OutputDecl,
    OutputRef,
    active_graph,
    resolve_graph,
    serialize_graph,
)

__all__ = [
    "EventRef",
    "ExternalDecl",
    "ExternalRef",
    "Graph",
    "Link",
    "NodeCall",
    "OutputDecl",
    "OutputRef",
    "active_graph",
    "resolve_graph",
    "serialize_graph",
]
