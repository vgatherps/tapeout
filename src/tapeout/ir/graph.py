"""Core Graph IR container with direct hashable dedup, namespaces, and ambient context."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from tapeout.ir.nodes import (
    ExternalDecl,
    FieldAccess,
    GraphNode,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef
from tapeout.ir.tags import MutableNodeState

_active_graph: Graph | None = None
_active_graph_depth: int = 0


def active_graph() -> Graph | None:
    """Return the currently active ambient ``Graph`` inside a ``with Graph() as g:`` block."""
    return _active_graph


def resolve_graph(graph: Graph | None = None) -> Graph:
    """Return ``graph`` (validated against any active ambient graph) or the active graph."""
    match (graph, _active_graph):
        case (None, None):
            raise RuntimeError("no Graph provided and no active `with Graph() as g:` context")
        case (Graph() as g, None) | (None, Graph() as g):
            return g
        case (Graph() as g1, Graph() as g2) if g1 is g2:
            return g1
        case _:
            raise ValueError(
                "cannot use a different Graph while an ambient `with Graph() as g:` "
                "context is active"
            )


def _iter_node_links(node: GraphNode) -> Iterator[Link]:
    """Yield every Link referenced by a GraphNode for existence validation."""
    if isinstance(node, NodeCall):
        for _, link in node.inputs:
            yield link
        for _, tspec in node.tensor_inputs:
            yield tspec.ref
        for _, links in node.aggregate_inputs:
            yield from links
        for _, tspecs in node.aggregate_tensor_inputs:
            for tspec in tspecs:
                yield tspec.ref
        for _, ev in node.events:
            yield ev
        for _, tev in node.tensor_events:
            yield tev.ref
    elif isinstance(node, FieldAccess):
        yield node.source
    elif isinstance(node, (TensorIndex, TensorSlice, TensorReshape, TensorTranspose)):
        yield node.source.ref
    elif isinstance(node, TensorGather):
        yield from node.sources


class Graph:
    """Mutable computation graph IR builder.

    Supports both explicit passing and optional ``with Graph() as g:`` ambient context
    (re-entrant for the same graph; nesting a distinct graph is disallowed).
    """

    def __init__(self) -> None:
        self._externals: dict[str, ExternalDecl] = {}
        self._nodes: list[GraphNode] = []
        self._node_states: list[MutableNodeState] = []
        self._dedup: dict[GraphNode, int] = {}
        self._unique_names: dict[str, int] = {}
        self._outputs: dict[str, OutputDecl] = {}
        self._ref_to_output_name: dict[Link, str] = {}
        self._trigger_groups: dict[str, tuple[str, ...]] = {}
        self._namespace_stack: list[str] = []

    def __enter__(self) -> Graph:
        global _active_graph, _active_graph_depth
        if _active_graph is not None and _active_graph is not self:
            raise RuntimeError("cannot nest a different Graph inside an active `with Graph()`")
        _active_graph = self
        _active_graph_depth += 1
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        global _active_graph, _active_graph_depth
        _active_graph_depth -= 1
        if _active_graph_depth == 0:
            _active_graph = None

    def _check_ambient(self) -> None:
        if _active_graph is not None and _active_graph is not self:
            raise ValueError(
                "cannot operate on a different Graph while an ambient `with Graph() as g:` "
                "context is active"
            )

    @property
    def externals(self) -> dict[str, ExternalDecl]:
        return dict(self._externals)

    @property
    def nodes(self) -> tuple[GraphNode, ...]:
        return tuple(self._nodes)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def outputs(self) -> dict[str, OutputDecl]:
        return dict(self._outputs)

    @property
    def trigger_groups(self) -> dict[str, tuple[str, ...]]:
        return dict(self._trigger_groups)

    def snapshot_node_ids(self) -> frozenset[int]:
        """Return the current set of registered node IDs (for delta-capture)."""
        return frozenset(range(len(self._nodes)))

    # ------------------------------------------------------------------
    # Hierarchical namespaces, tags & unique names
    # ------------------------------------------------------------------

    @contextmanager
    def namespace(self, name: str) -> Iterator[None]:
        self._check_ambient()
        if not name:
            raise ValueError("namespace name must be non-empty")
        if "/" in name:
            raise ValueError(f"namespace segment {name!r} must not contain '/'")
        self._namespace_stack.append(name)
        try:
            yield
        finally:
            self._namespace_stack.pop()

    def current_namespace_tags(self) -> frozenset[str]:
        if not self._namespace_stack:
            return frozenset()
        tags: set[str] = set()
        prefix: list[str] = []
        for part in self._namespace_stack:
            prefix.append(part)
            tags.add("/".join(prefix))
        return frozenset(tags)

    def node_state(self, node_id: int) -> MutableNodeState:
        return self._node_states[node_id]

    def register_unique_name(self, node_id: int, name: str) -> None:
        self._check_ambient()
        if not name:
            raise ValueError("unique_name must be non-empty")
        if not (0 <= node_id < len(self._nodes)):
            raise IndexError(f"node_id {node_id} out of range (0..{len(self._nodes)})")
        existing = self._unique_names.get(name)
        if existing is not None and existing != node_id:
            raise ValueError(
                f"unique_name {name!r} already assigned to node {existing} "
                f"(cannot assign to {node_id})"
            )
        if existing is None:
            self._unique_names[name] = node_id
            self._node_states[node_id].unique_names.append(name)

    def node_id_for_unique_name(self, name: str) -> int | None:
        return self._unique_names.get(name)

    def unique_names_for_node(self, node_id: int) -> tuple[str, ...]:
        return tuple(self._node_states[node_id].unique_names)

    # ------------------------------------------------------------------
    # Ref validation & node registration
    # ------------------------------------------------------------------

    def _validate_endpoint(self, ref: OutputRef | ExternalRef) -> None:
        if isinstance(ref, OutputRef):
            if not (0 <= ref.node_id < len(self._nodes)):
                raise ValueError(
                    f"OutputRef references unknown node_id {ref.node_id} "
                    f"(graph has {len(self._nodes)} nodes)"
                )
        elif ref.name not in self._externals:
            raise ValueError(f"ExternalRef references undeclared external {ref.name!r}")

    def _validate_link(self, link: Link) -> None:
        if isinstance(link, EventRef):
            self._validate_endpoint(link.trigger)
            self._validate_endpoint(link.data)
        else:
            self._validate_endpoint(link)

    def add_node(self, node: GraphNode) -> int:
        self._check_ambient()
        for link in _iter_node_links(node):
            self._validate_link(link)

        existing = self._dedup.get(node)
        if existing is not None:
            return existing
        node_id = len(self._nodes)
        self._nodes.append(node)
        self._node_states.append(MutableNodeState())
        self._dedup[node] = node_id
        return node_id

    # ------------------------------------------------------------------
    # Low-level external, output & trigger group declarations
    # ------------------------------------------------------------------

    def _register_external(self, decl: ExternalDecl) -> ExternalDecl:
        self._check_ambient()
        existing = self._externals.get(decl.name)
        if existing is not None:
            if existing != decl:
                raise ValueError(
                    f"external {decl.name!r} already declared as {existing!r}, "
                    f"cannot redeclare as {decl!r}"
                )
            return existing
        self._externals[decl.name] = decl
        return decl

    def declare_scalar_external(self, name: str, type_name: str) -> ExternalDecl:
        return self._register_external(ExternalDecl(name=name, type_name=type_name))

    def declare_tensor_external(
        self, name: str, type_name: str, shape: tuple[int, ...]
    ) -> ExternalDecl:
        return self._register_external(ExternalDecl(name=name, type_name=type_name, shape=shape))

    def add_output_ref(
        self,
        name: str,
        ref: Link,
        *,
        type_name: str,
        shape: tuple[int, ...] | None = None,
    ) -> OutputDecl:
        self._check_ambient()
        if not name:
            raise ValueError("output name must be non-empty")
        if name in self._outputs:
            raise ValueError(f"output {name!r} is already registered")
        self._validate_link(ref)
        decl = OutputDecl(name=name, ref=ref, type_name=type_name, shape=shape)
        self._outputs[name] = decl
        self._ref_to_output_name.setdefault(ref, name)
        return decl

    def output_name_for_ref(self, ref: Link) -> str | None:
        """Return the first registered output name for ``ref``, or None if not registered."""
        return self._ref_to_output_name.get(ref)

    def declare_trigger_group(self, name: str, externals: Sequence[str]) -> None:
        self._check_ambient()
        if not name:
            raise ValueError("trigger group name must be non-empty")
        if name in self._trigger_groups:
            raise ValueError(f"trigger group {name!r} already exists")
        ext_tuple = tuple(externals)
        if not ext_tuple:
            raise ValueError(f"trigger group {name!r} must contain at least one external")
        seen: set[str] = set()
        for ext_name in ext_tuple:
            if ext_name in seen:
                raise ValueError(
                    f"trigger group {name!r} lists duplicate external {ext_name!r}"
                )
            seen.add(ext_name)
            if ext_name not in self._externals:
                raise ValueError(f"trigger group {name!r} references unknown external {ext_name!r}")
        self._trigger_groups[name] = ext_tuple

    def to_dict(self) -> dict[str, Any]:
        from tapeout.ir.serialize import serialize_graph

        return serialize_graph(self)

    def to_json(self) -> str:
        """Serialize directly to strict RFC-8259 JSON (allow_nan=False for C++ parsers)."""
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
