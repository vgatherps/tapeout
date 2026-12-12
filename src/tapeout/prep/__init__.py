"""Graph preparation pipeline: registry loading, graph snapshots, validation, DCE, and lowering."""

from __future__ import annotations

from tapeout.prep.access_table import (
    RUNTIME_CALL_KINDS,
    AccessTable,
    CallId,
    CallKind,
    DataEdge,
    EventEdge,
    MethodAccess,
)
from tapeout.prep.call_graph import (
    PreparedGraph,
    build_access_table_and_call_graph,
    prepare_graph,
)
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
    "AccessTable",
    "CallId",
    "CallKind",
    "CompactedGraph",
    "DataEdge",
    "EventEdge",
    "FieldResolution",
    "GraphPrepError",
    "GraphSnapshot",
    "GraphValidationError",
    "MAX_TENSOR_ELEMENTS",
    "MethodAccess",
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
    "PreparedGraph",
    "RUNTIME_CALL_KINDS",
    "RegistryError",
    "SUPPORTED_GRAPH_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSION",
    "TypeDef",
    "TypeField",
    "TypeKind",
    "ValidatedGraph",
    "ValueTypeInfo",
    "build_access_table_and_call_graph",
    "eliminate_dead_nodes",
    "load_graph_dict",
    "load_graph_json",
    "load_registry",
    "prepare_graph",
    "snapshot_from_graph",
    "validate_graph",
]
