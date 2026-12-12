"""Graph preparation pipeline: registry loading, graph snapshots, validation, DCE, and lowering."""

from __future__ import annotations

from tapeout.prep.dce import CompactedGraph, eliminate_dead_nodes
from tapeout.prep.errors import GraphPrepError, GraphValidationError, RegistryError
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
from tapeout.prep.validator import (
    MAX_TENSOR_ELEMENTS,
    PTRDIFF_MAX,
    FieldResolution,
    ValidatedGraph,
    ValueTypeInfo,
    validate_graph,
)

__all__ = [
    "CompactedGraph",
    "FieldResolution",
    "GraphPrepError",
    "GraphSnapshot",
    "GraphValidationError",
    "MAX_TENSOR_ELEMENTS",
    "MethodDef",
    "MethodKind",
    "NodeDef",
    "NodeRegistry",
    "PTRDIFF_MAX",
    "ParamField",
    "ParamSchema",
    "PortAccess",
    "PortDef",
    "PortKind",
    "RegistryError",
    "SUPPORTED_GRAPH_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSION",
    "TypeDef",
    "TypeField",
    "TypeKind",
    "ValidatedGraph",
    "ValueTypeInfo",
    "eliminate_dead_nodes",
    "load_graph_dict",
    "load_graph_json",
    "load_registry",
    "snapshot_from_graph",
    "validate_graph",
]
