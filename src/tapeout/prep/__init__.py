"""Graph preparation pipeline: registry loading, graph snapshots, validation, DCE, and lowering."""

from __future__ import annotations

from tapeout.prep.registry import (
    SUPPORTED_SCHEMA_VERSION,
    MethodDef,
    MethodKind,
    NodeDef,
    NodeRegistry,
    ParamField,
    ParamSchema,
    PortAccess,
    PortDef,
    PortKind,
    TypeDef,
    TypeField,
    TypeKind,
    load_registry,
)
from tapeout.prep.snapshot import (
    SUPPORTED_GRAPH_SCHEMA_VERSION,
    GraphSnapshot,
    load_graph_dict,
    load_graph_json,
    snapshot_from_graph,
)

__all__ = [
    "GraphSnapshot",
    "MethodDef",
    "MethodKind",
    "NodeDef",
    "NodeRegistry",
    "ParamField",
    "ParamSchema",
    "PortAccess",
    "PortDef",
    "PortKind",
    "SUPPORTED_GRAPH_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSION",
    "TypeDef",
    "TypeField",
    "TypeKind",
    "load_graph_dict",
    "load_graph_json",
    "load_registry",
    "snapshot_from_graph",
]
