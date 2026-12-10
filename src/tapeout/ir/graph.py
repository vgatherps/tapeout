"""Core Graph IR container with strict validation, canonical dedup, and ambient context."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Literal

import numpy as np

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

_ACTIVE_GRAPH: ContextVar[Graph | None] = ContextVar("tapeout_active_graph", default=None)


def active_graph() -> Graph | None:
    """Return the currently active ambient ``Graph`` inside a ``with Graph() as g:`` block."""
    return _ACTIVE_GRAPH.get()


def resolve_graph(graph: Graph | None = None) -> Graph:
    """Return ``graph`` (validated against active ambient graph if set) or the active graph."""
    current = _ACTIVE_GRAPH.get()
    if graph is not None:
        if current is not None and graph is not current:
            raise ValueError(
                "cannot use a different Graph while an ambient `with Graph() as g:` "
                "context is active"
            )
        return graph
    if current is None:
        raise RuntimeError(
            "no Graph provided and no active `with Graph() as g:` context"
        )
    return current


def _validate_positive_shape(shape: tuple[int, ...], *, context: str) -> tuple[int, ...]:
    if len(shape) not in (1, 2):
        raise ValueError(f"{context} supports rank 1 or 2, got shape {shape}")
    out: list[int] = []
    for d in shape:
        if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)):
            raise TypeError(f"{context} dimensions must be ints (not bool), got {type(d).__name__}")
        di = int(d)
        if di < 1:
            raise ValueError(f"{context} dimensions must be >= 1, got {shape}")
        out.append(di)
    return tuple(out)


def _encode_wire_value(value: Any) -> Any:
    """Convert floats/NumPy scalars/arrays into strict JSON-safe values (no raw NaN/Inf)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if isinstance(value, np.ndarray):
        arr = np.asfortranarray(value)
        return {
            "shape": [int(d) for d in arr.shape],
            "data": [_encode_wire_value(x) for x in arr.ravel(order="F")],
        }
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object keys must be str, got {type(k).__name__}: {k!r}")
            out[k] = _encode_wire_value(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_encode_wire_value(v) for v in value]
    return value


def _canonical_json_key(value: Any) -> str:
    """Stable hashable representation preserving JSON type distinctions (e.g. true vs 1 vs 1.0)."""
    encoded = _encode_wire_value(value)
    if encoded is None:
        return "null"
    return json.dumps(encoded, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _dedup_key(node: GraphNode) -> Any:
    """Compute a structural deduplication key with canonical port and JSON ordering."""
    if isinstance(node, NodeCall):
        return (
            "NodeCall",
            node.definition,
            tuple(sorted(node.inputs)),
            tuple(sorted(node.tensor_inputs)),
            tuple(sorted(node.aggregate_inputs)),
            tuple(sorted(node.aggregate_tensor_inputs)),
            tuple(sorted(node.events)),
            tuple(sorted(node.tensor_events)),
            _canonical_json_key(dict(sorted(node.nttp_args))),
            _canonical_json_key(node.params_json),
            node.map_variant,
        )
    return node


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


def _validate_node_invariants(node: GraphNode) -> None:
    """Validate structural invariants on built-in tensor IR nodes."""
    if isinstance(node, TensorGather):
        shape = _validate_positive_shape(node.shape, context="TensorGather")
        expected = math.prod(shape)
        if len(node.sources) != expected:
            raise ValueError(
                f"TensorGather shape {shape} requires {expected} sources, got {len(node.sources)}"
            )
    elif isinstance(node, TensorReshape):
        shape = _validate_positive_shape(node.shape, context="TensorReshape")
        if math.prod(shape) != math.prod(node.source.shape):
            raise ValueError(
                f"TensorReshape cannot reshape {node.source.shape} to {shape}"
            )
    elif isinstance(node, TensorIndex):
        if len(node.indices) != len(node.source.shape):
            raise ValueError(
                f"TensorIndex expected {len(node.source.shape)} indices, got {len(node.indices)}"
            )
        for axis, (idx, dim) in enumerate(zip(node.indices, node.source.shape, strict=True)):
            if isinstance(idx, (bool, np.bool_)) or not (0 <= idx < dim):
                raise IndexError(f"TensorIndex {idx} out of bounds for axis {axis} (size {dim})")
    elif isinstance(node, TensorTranspose):
        if len(node.source.shape) != 2:
            raise ValueError(
                f"TensorTranspose requires a 2D source tensor, got shape {node.source.shape}"
            )
        if node.axes != (1, 0):
            raise ValueError(f"TensorTranspose axes must be (1, 0), got {node.axes}")


class Graph:
    """Mutable computation graph IR builder.

    Supports both explicit passing and optional ``with Graph() as g:`` ambient context.
    When an ambient context is active, all mutations validate against the active graph
    to prevent cross-graph mistakes.
    """

    def __init__(self) -> None:
        self._externals: dict[str, ExternalDecl] = {}
        self._nodes: list[GraphNode] = []
        self._node_states: list[MutableNodeState] = []
        self._dedup: dict[Any, int] = {}
        self._unique_names: dict[str, int] = {}
        self._outputs: dict[str, OutputDecl] = {}
        self._ref_to_output_name: dict[Link, str] = {}
        self._trigger_groups: dict[str, tuple[str, ...]] = {}
        self._namespace_stack: list[str] = []
        self._context_tokens: list[Token[Graph | None]] = []

    def __enter__(self) -> Graph:
        self._context_tokens.append(_ACTIVE_GRAPH.set(self))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        token = self._context_tokens.pop()
        _ACTIVE_GRAPH.reset(token)

    def _check_ambient(self) -> None:
        current = _ACTIVE_GRAPH.get()
        if current is not None and current is not self:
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
        _validate_node_invariants(node)
        for link in _iter_node_links(node):
            self._validate_link(link)

        key = _dedup_key(node)
        existing = self._dedup.get(key)
        if existing is not None:
            return existing
        node_id = len(self._nodes)
        self._nodes.append(node)
        self._node_states.append(MutableNodeState())
        self._dedup[key] = node_id
        return node_id

    # ------------------------------------------------------------------
    # Low-level external, output & trigger group declarations
    # ------------------------------------------------------------------

    def declare_external(
        self,
        name: str,
        *,
        kind: Literal["scalar", "tensor"],
        type_name: str,
        shape: tuple[int, ...] | None = None,
        default_json: Any = None,
    ) -> ExternalDecl:
        self._check_ambient()
        if not name:
            raise ValueError("external name must be non-empty")
        validated_shape: tuple[int, ...] | None = None
        if kind == "tensor":
            if shape is None:
                raise ValueError(f"tensor external {name!r} requires a shape")
            validated_shape = _validate_positive_shape(shape, context=f"external {name!r}")
            if default_json is not None:
                arr = np.asfortranarray(np.asarray(default_json))
                if arr.shape != validated_shape:
                    raise ValueError(
                        f"external tensor {name!r} default shape {arr.shape} "
                        f"does not match {validated_shape}"
                    )
                default_json = arr
        elif shape is not None:
            raise ValueError(f"scalar external {name!r} must not specify a shape")

        encoded_default = _encode_wire_value(default_json)
        decl = ExternalDecl(
            name=name,
            kind=kind,
            type_name=type_name,
            shape=validated_shape,
            default_json=encoded_default,
        )
        existing = self._externals.get(name)
        if existing is not None:
            same = (
                existing.kind == decl.kind
                and existing.type_name == decl.type_name
                and existing.shape == decl.shape
                and _canonical_json_key(existing.default_json)
                == _canonical_json_key(decl.default_json)
            )
            if not same:
                raise ValueError(
                    f"external {name!r} already declared with {existing!r}, "
                    f"cannot redeclare as {decl!r}"
                )
            return existing
        self._externals[name] = decl
        return decl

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
        validated_shape = (
            _validate_positive_shape(shape, context=f"output {name!r}")
            if shape is not None
            else None
        )
        decl = OutputDecl(name=name, ref=ref, type_name=type_name, shape=validated_shape)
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
