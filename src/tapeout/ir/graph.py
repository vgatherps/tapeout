"""Core Graph IR container with direct hashable dedup, namespaces, and typed API."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from tapeout.ir.nodes import (
    ExternalDecl,
    FieldAccess,
    GraphNode,
    NodeCall,
    OutputDecl,
    StructuralConstant,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.ir.tags import MutableNodeState
from tapeout.registry.contracts import (
    GraphContracts,
    NodeFamilyContract,
    ValueFamilyContract,
    diff_node_contract,
    diff_type_contract,
)
from tapeout.registry.structural import ValueType

if TYPE_CHECKING:
    from tapeout.types.edge import Edge
    from tapeout.types.links import External, Value
    from tapeout.types.scalar import ExternalFactory, Scalar, ScalarFactory
    from tapeout.types.tensor import Tensor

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
        self._nodes: dict[int, GraphNode] = {}
        self._node_states: dict[int, MutableNodeState] = {}
        self._next_node_id: int = 0
        self._dedup: dict[GraphNode, int] = {}
        self._unique_names: dict[str, int] = {}
        self._unique_name_handles: dict[str, Any] = {}
        self._outputs: dict[str, OutputDecl] = {}
        self._ref_to_output_name: dict[Link, str] = {}
        self._trigger_groups: dict[str, tuple[str, ...]] = {}
        self._namespace_stack: list[str] = []
        self._type_contracts: dict[str, ValueFamilyContract] = {}
        self._node_contracts: dict[str, NodeFamilyContract] = {}
        self._output_types: dict[tuple[int, str], ValueType] = {}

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
    def nodes(self) -> Mapping[int, GraphNode]:
        return MappingProxyType(self._nodes)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def outputs(self) -> dict[str, OutputDecl]:
        return dict(self._outputs)

    @property
    def trigger_groups(self) -> dict[str, tuple[str, ...]]:
        return dict(self._trigger_groups)

    @property
    def contracts(self) -> GraphContracts:
        return GraphContracts(types=self._type_contracts, nodes=self._node_contracts)

    def known_value_type(self, ref: Link) -> ValueType | None:
        """Return the known concrete ``ValueType`` of ``ref``'s data endpoint, if any."""
        ep = data_of(ref)
        if isinstance(ep, ExternalRef):
            ext = self._externals.get(ep.name)
            return ext.value_type if ext is not None else None
        recorded = self._output_types.get((ep.node_id, ep.port))
        if recorded is not None:
            return recorded
        node = self._nodes.get(ep.node_id)
        if isinstance(node, FieldAccess) and ep.port == "field":
            return node.field_type
        if isinstance(node, TensorIndex) and ep.port == "element":
            return node.element_type
        if (
            isinstance(node, (TensorGather, TensorSlice, TensorReshape, TensorTranspose))
            and ep.port == "value"
        ):
            return node.element_type
        return None

    def record_output_type(self, node_id: int, port: str, value_type: ValueType) -> None:
        """Record the resolved concrete output ``ValueType`` for a ``NodeCall`` output port."""
        self._check_ambient()
        known = self.known_value_type(OutputRef(node_id=node_id, port=port))
        if known is not None:
            if known != value_type:
                raise TypeError(
                    f"conflicting concrete output type for node {node_id}.{port}: "
                    f"expected {known.format_display()!r}, got {value_type.format_display()!r}"
                )
            return
        self._output_types[(node_id, port)] = value_type

    def output_type(self, node_id: int, port: str) -> ValueType | None:
        """Return the recorded concrete output ``ValueType`` for ``(node_id, port)``, if any."""
        return self._output_types.get((node_id, port))

    def record_type_contract(self, contract: ValueFamilyContract) -> None:
        """Record the originating value-family contract used while authoring this graph."""
        self._check_ambient()
        existing = self._type_contracts.get(contract.name)
        if existing is not None:
            if existing is contract:
                return
            if diff_type_contract(existing, contract):
                raise ValueError(
                    f"conflicting generated bindings for value family {contract.name!r} "
                    f"in the same Graph"
                )
            return
        self._type_contracts[contract.name] = contract

    def record_node_contract(self, contract: NodeFamilyContract) -> None:
        """Record the originating node-family contract used while authoring this graph."""
        self._check_ambient()
        existing = self._node_contracts.get(contract.name)
        if existing is not None:
            if existing is contract:
                return
            if diff_node_contract(existing, contract):
                raise ValueError(
                    f"conflicting generated bindings for node family {contract.name!r} "
                    f"in the same Graph"
                )
            return
        self._node_contracts[contract.name] = contract

    def snapshot_node_ids(self) -> frozenset[int]:
        """Return the current set of registered node IDs (for delta-capture)."""
        return frozenset(self._nodes)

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

    def register_unique_name(self, node_id: int, name: str, *, handle: Any = None) -> None:
        self._check_ambient()
        if not name:
            raise ValueError("unique_name must be non-empty")
        if node_id not in self._nodes:
            raise KeyError(f"unknown node_id {node_id}")
        existing = self._unique_names.get(name)
        if existing is not None and existing != node_id:
            raise ValueError(
                f"unique_name {name!r} already assigned to node {existing} "
                f"(cannot assign to {node_id})"
            )
        if existing is None:
            self._unique_names[name] = node_id
            self._node_states[node_id].unique_names.append(name)
        if handle is not None and name not in self._unique_name_handles:
            self._unique_name_handles[name] = handle

    def node_id_for_unique_name(self, name: str) -> int | None:
        return self._unique_names.get(name)

    def unique_names_for_node(self, node_id: int) -> tuple[str, ...]:
        return tuple(self._node_states[node_id].unique_names)

    def get_by_unique_name[H](self, name: str, expected_type: type[H]) -> H:
        """Look up a registered edge or ``NodeOutputs`` handle by its globally unique name."""
        if name not in self._unique_name_handles:
            raise KeyError(f"no handle registered with unique_name {name!r}")
        handle = self._unique_name_handles[name]
        if not isinstance(handle, expected_type):
            raise TypeError(
                f"unique_name {name!r} refers to {type(handle).__name__}, "
                f"expected {expected_type.__name__}"
            )
        return handle

    # ------------------------------------------------------------------
    # Ref validation & node registration
    # ------------------------------------------------------------------

    def _validate_endpoint(self, ref: OutputRef | ExternalRef) -> None:
        if isinstance(ref, OutputRef):
            if ref.node_id not in self._nodes:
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

        # Each parameterized call owns a separate runtime assignment.
        dedup = not isinstance(node, NodeCall) or node.params is None
        if dedup:
            existing = self._dedup.get(node)
            if existing is not None:
                return existing
        node_id = self._next_node_id
        self._next_node_id += 1
        self._nodes[node_id] = node
        self._node_states[node_id] = MutableNodeState()
        if dedup:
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

    def declare_scalar_external(self, name: str, type_name: ValueType | str) -> ExternalDecl:
        return self._register_external(ExternalDecl(name=name, type_name=type_name))

    def declare_tensor_external(
        self, name: str, type_name: ValueType | str, shape: tuple[int, ...]
    ) -> ExternalDecl:
        return self._register_external(ExternalDecl(name=name, type_name=type_name, shape=shape))

    def add_output_ref(
        self,
        name: str,
        ref: Link,
        *,
        type_name: ValueType | str,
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

    # ------------------------------------------------------------------
    # Typed external, output & trigger group helpers (open over ANY generated type!)
    # ------------------------------------------------------------------

    def add_constant[E: Scalar[Value]](
        self, value: float, scalar_type: ScalarFactory[E]
    ) -> E:
        """Return a fixed F32 or F64 value, shared by type and target precision."""
        from tapeout.types.scalar import Scalar, output_scalar

        cls_obj: object = scalar_type
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, Scalar)):
            raise TypeError(f"add_constant expects a Scalar subclass, got {scalar_type!r}")
        name = cast(Literal["F32", "F64"], scalar_type.type_name())
        node_id = self.add_node(StructuralConstant(name, value))
        return output_scalar(self, node_id, "output", scalar_type)

    def add_external[E: Edge[External]](
        self, name: str, external_type: ExternalFactory[E]
    ) -> E:
        """Declare a typed scalar external input for any generated type."""
        from tapeout.types.scalar import Scalar

        cls_obj: object = external_type
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, Scalar)):
            raise TypeError(f"add_external expects a Scalar subclass, got {external_type!r}")
        return external_type._make_external(name, self)

    @overload
    def add_external_tensor[E: Scalar[Value]](
        self,
        /,
        name: str,
        element_type: ScalarFactory[E],
        shape: tuple[int],
        **nttp_args: Any,
    ) -> Tensor[E, tuple[int], External]: ...

    @overload
    def add_external_tensor[E: Scalar[Value]](
        self,
        /,
        name: str,
        element_type: ScalarFactory[E],
        shape: tuple[int, int],
        **nttp_args: Any,
    ) -> Tensor[E, tuple[int, int], External]: ...

    @overload
    def add_external_tensor[E: Scalar[Value]](
        self,
        name: str,
        element_type: ScalarFactory[E],
        shape: tuple[int],
        /,
        **nttp_args: Any,
    ) -> Tensor[E, tuple[int], External]: ...

    @overload
    def add_external_tensor[E: Scalar[Value]](
        self,
        name: str,
        element_type: ScalarFactory[E],
        shape: tuple[int, int],
        /,
        **nttp_args: Any,
    ) -> Tensor[E, tuple[int, int], External]: ...

    def add_external_tensor(
        self,
        /,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Declare a typed 1D or 2D tensor external input over any generated element type."""
        from tapeout.types.scalar import Scalar
        from tapeout.types.tensor import Tensor

        if len(args) > 3:
            raise TypeError(
                f"add_external_tensor() takes 3 positional arguments but {len(args)} were given"
            )
        nttp_args = dict(kwargs)
        bound: list[Any] = list(args)
        for param_name in ("name", "element_type", "shape")[len(args) :]:
            if param_name not in nttp_args:
                raise TypeError(
                    f"add_external_tensor() missing required argument: {param_name!r}"
                )
            bound.append(nttp_args.pop(param_name))
        name, element_type, shape = bound

        cls_obj: object = element_type
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, Scalar)):
            raise TypeError(
                f"add_external_tensor expects a Scalar element_type, got {element_type!r}"
            )
        ext_tensor_fn = getattr(element_type, "_make_external_tensor", None)
        if ext_tensor_fn is not None:
            return ext_tensor_fn(name, shape, self, **nttp_args)
        if nttp_args:
            raise TypeError(
                f"add_external_tensor received unexpected template arg(s) "
                f"{sorted(nttp_args)} for non-parameterized type {element_type.type_name()!r}"
            )
        decl = self.declare_tensor_external(name, ValueType.plain(element_type.type_name()), shape)
        assert decl.shape is not None
        ext_ref = ExternalRef(name=name)
        return Tensor(
            element_type,
            self,
            spec=TensorSpec(ref=EventRef(trigger=ext_ref, data=ext_ref), shape=decl.shape),
            element_value_type=decl.value_type,
        )

    def add_output(self, name: str, value: Edge[Value]) -> OutputDecl:
        """Register a typed ``Scalar`` or ``Tensor`` (lazy or realized) as a named output."""
        from tapeout.types.edge import Edge
        from tapeout.types.tensor import Tensor

        if not isinstance(value, Edge):
            raise TypeError(f"add_output expects an Edge, got {type(value).__name__}")
        if value.graph is not self:
            raise ValueError("cannot register an output from a different Graph")

        if isinstance(value, Tensor):
            spec = value.materialize()
            return self.add_output_ref(
                name,
                spec.ref,
                type_name=value.element_value_type,
                shape=spec.shape,
            )

        from tapeout.types.scalar import Scalar

        vt: ValueType = (
            value.value_type if isinstance(value, Scalar) else ValueType.plain(value.type_name())
        )
        return self.add_output_ref(name, value.ref, type_name=vt, shape=None)

    def output_name_for(self, edge: Edge[Value]) -> str | None:
        """Return the registered output name for ``edge`` without mutating lazy tensors."""
        from tapeout.types.edge import Edge
        from tapeout.types.tensor import Tensor

        if not isinstance(edge, Edge):
            raise TypeError(f"output_name_for expects an Edge, got {type(edge).__name__}")
        if edge.graph is not self:
            raise ValueError("cannot query output_name_for() on an edge from a different Graph")
        if isinstance(edge, Tensor) and edge.is_lazy:
            return None
        return self.output_name_for_ref(edge.ref)

    def add_trigger_group(self, name: str, externals: Sequence[Edge[External]]) -> None:
        """Register a named trigger group from typed external handles."""
        from tapeout.types.edge import Edge

        names: list[str] = []
        for ext in externals:
            if not isinstance(ext, Edge):
                raise TypeError(
                    f"add_trigger_group expects External Edge handles, got {type(ext).__name__}"
                )
            if ext.graph is not self:
                raise ValueError(
                    f"trigger group {name!r} received an external handle from a different Graph"
                )
            if not ext.is_external:
                raise TypeError(
                    f"trigger group {name!r} requires external handles, got non-external edge"
                )
            endpoint = data_of(ext.ref)
            assert isinstance(endpoint, ExternalRef)
            names.append(endpoint.name)
        self.declare_trigger_group(name, names)

    def to_dict(self) -> dict[str, Any]:
        from tapeout.ir.serialize import serialize_graph

        return serialize_graph(self)

    def to_json(self) -> str:
        """Serialize directly to strict RFC-8259 JSON (allow_nan=False for C++ parsers)."""
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
