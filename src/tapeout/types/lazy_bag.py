"""Tensor data shared by handles, including symbolic column-major scalar inputs."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import prod
from typing import Any, Generic, Protocol

from typing_extensions import TypeVar

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.nodes import (
    DimIndex,
    DimSpec,
    GatherSource,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    _validate_positive_shape,
)
from tapeout.ir.refs import Endpoint, OutputRef
from tapeout.ir.tags import TagSet
from tapeout.ir.tensor_view import TensorView, tensor_view
from tapeout.registry.structural import ValueType
from tapeout.types.links import Value
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.slice_utils import compute_output_shape, normalize_indices

E = TypeVar("E", covariant=True, bound=Scalar[Value])


class _ScalarInput(ScalarFactory[E], Protocol[E]):
    """Infer the plain element from the factory, regardless of the input's binding."""

    @property
    def graph(self) -> Graph: ...

    @property
    def value_type(self) -> ValueType: ...

    @property
    def _to_data(self) -> Endpoint: ...


@dataclass(slots=True, eq=False)
class _TensorData(Generic[E]):
    _element_type: type[ScalarFactory[E]]
    _graph: Graph
    _shape: tuple[int, ...]
    _element_value_type: ValueType
    _spec: TensorSpec | None
    _transpose: _TensorData[E] | None = None
    _reshapes: dict[tuple[int, ...], _TensorData[E]] | None = None

    @property
    def element_type(self) -> type[ScalarFactory[E]]:
        return self._element_type

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def element_value_type(self) -> ValueType:
        return self._element_value_type


@dataclass(slots=True, eq=False)
class _Sources:
    """One flat order and its storage, shared by every reshape."""

    endpoints: tuple[GatherSource, ...]
    stride: int = 1
    # The slice, its source and its indices, until neighbouring elements of a bag are stored.
    slice_of: tuple[LazyBag[Any], LazyBag[Any], tuple[DimSpec, ...]] | None = None
    storage: TensorSpec | None = None

    @classmethod
    def gather(cls, graph: Graph, elements: Iterable[GatherSource]) -> _Sources:
        """Index the storage tensor so equivalent views share a gather."""
        nodes = graph.nodes
        views: dict[OutputRef, TensorView] = {}

        def canonical(source: GatherSource) -> GatherSource:
            if not isinstance(source, TensorIndex) or not isinstance(source.source.ref, OutputRef):
                return source
            ref = source.source.ref
            if ref not in views:
                views[ref] = tensor_view(nodes, ref)
            view = views[ref]
            if not view.transforms:
                return source
            root = view.transforms[-1].source
            flat = view.source_index(source)
            rows = root.shape[0]
            indices = (flat,) if len(root.shape) == 1 else (flat % rows, flat // rows)
            return TensorIndex(root, indices, source.element_type)

        return cls(tuple(map(canonical, elements)))

    def transpose(self, rows: int, cols: int) -> _Sources:
        if rows == 1 or cols == 1:
            return self
        # In column-major order (r, c) moves from r + rows*c to c + cols*r.
        # Multiplying the new index by rows recovers the old one modulo N-1.
        # The last element stays last, distinct from index zero.
        return _Sources(self.endpoints, self.stride * rows % (rows * cols - 1))

    def select(self, indices: Iterable[int]) -> tuple[GatherSource, ...]:
        endpoints, stride = self.endpoints, self.stride
        if stride == 1:
            return tuple(endpoints[i] for i in indices)
        last = len(endpoints) - 1
        return tuple(endpoints[i * stride % last if i != last else last] for i in indices)


def _positions(dim: DimSpec) -> range:
    if isinstance(dim, DimIndex):
        return range(dim.index, dim.index + 1)
    return range(dim.start, dim.stop, dim.step)


class LazyBag(_TensorData[E]):
    """Keep symbolic inputs for indexing even after the first consumer creates a gather."""

    __slots__ = ("_sources", "_tags")

    def __init__(
        self,
        element_type: type[ScalarFactory[E]],
        shape: tuple[int, ...],
        elements: Iterable[_ScalarInput[E]] | _Sources,
        graph: Graph,
        element_value_type: ValueType | None = None,
    ) -> None:
        if isinstance(elements, _Sources):
            assert element_value_type is not None
            sources = elements
        else:
            resolve_graph(graph)
            _validate_positive_shape(shape, context="LazyBag")
            value_type = element_value_type

            def endpoints() -> Iterator[GatherSource]:
                nonlocal value_type
                nodes = graph.nodes
                for elem in elements:
                    if not isinstance(elem, Scalar) or type(elem) is not element_type:
                        raise TypeError(
                            f"expected Scalar edges of type {element_type.__name__}, "
                            f"got {type(elem).__name__}"
                        )
                    if elem.graph is not graph:
                        raise ValueError("cannot combine edges from different Graph instances")
                    if value_type is None:
                        value_type = elem.value_type
                    elif elem.value_type != value_type:
                        raise TypeError(
                            f"mixed element types: expected {value_type.format_display()}, "
                            f"got {elem.value_type.format_display()}"
                        )
                    ref = elem._to_data
                    # Use the same gather key as a stack of the original tensors.
                    if isinstance(ref, OutputRef) and ref.port == "element":
                        node = nodes.get(ref.node_id)
                        if isinstance(node, TensorIndex):
                            yield node
                            continue
                    yield ref

            sources = _Sources.gather(graph, endpoints())
            if len(sources.endpoints) != prod(shape):
                raise ValueError(
                    f"LazyBag shape {shape} requires {prod(shape)} elements, "
                    f"got {len(sources.endpoints)}"
                )
            assert value_type is not None
            element_value_type = value_type
        super().__init__(element_type, graph, shape, element_value_type, None)
        self._sources = sources
        self._tags = TagSet()

    @staticmethod
    def _assemble[S: Scalar[Value]](
        first: _ScalarInput[S],
        elements: Iterable[_ScalarInput[S]],
        shape: tuple[int, ...],
        element_type: type[ScalarFactory[S]] | None,
    ) -> LazyBag[S]:
        factory = element_type if element_type is not None else type(first)
        if not isinstance(first, Scalar):
            raise TypeError(f"expected Scalar edges, got {type(first).__name__}")
        return LazyBag(factory, shape, elements, first.graph)

    def _at(self, row: int, col: int = 0) -> GatherSource:
        index = col * self.shape[0] + row
        sources = self._sources
        if sources.stride != 1 and index != len(sources.endpoints) - 1:
            index = index * sources.stride % (len(sources.endpoints) - 1)
        return sources.endpoints[index]

    def at(self, *indices: int) -> E:
        if len(indices) != len(self.shape):
            raise IndexError(f"expected {len(self.shape)} indices, got {len(indices)}")
        dims = normalize_indices(indices, self.shape)
        if not all(isinstance(dim, DimIndex) for dim in dims):
            raise TypeError("LazyBag.at requires an integer index for every axis")
        return self._value_at(dims)

    def _value_at(self, dims: tuple[DimSpec, ...]) -> E:
        ref = self._at(*(d.index for d in dims if isinstance(d, DimIndex)))
        if isinstance(ref, TensorIndex):
            ref = OutputRef(self.graph.add_node(ref), "element")
        return self.element_type._make_value(ref, self.graph, value_type=self.element_value_type)

    def slice_by_dims(self, dims: tuple[DimSpec, ...]) -> E | LazyBag[E]:
        shape = compute_output_shape(dims)
        if not shape:
            return self._value_at(dims)
        if shape == self.shape:
            return LazyBag(
                self.element_type, shape, self._sources, self.graph, self.element_value_type
            )
        cols = _positions(dims[1]) if len(dims) == 2 else range(1)
        rows, height = _positions(dims[0]), self.shape[0]
        indices = [col * height + row for col in cols for row in rows]
        sources = _Sources(self._sources.select(indices))
        bag = LazyBag(self.element_type, shape, sources, self.graph, self.element_value_type)
        if indices[-1] - indices[0] == len(indices) - 1:
            sources.slice_of = (bag, self, dims)
        return bag

    def transpose(self) -> LazyBag[E]:
        if len(self.shape) != 2:
            raise ValueError(f"transpose requires a 2D LazyBag, got shape {self.shape}")
        sources = self._sources.transpose(self.shape[0], self.shape[1])
        return LazyBag(
            self.element_type, self.shape[::-1], sources, self.graph, self.element_value_type
        )

    def reshape(self, new_shape: tuple[int, ...]) -> LazyBag[E]:
        _validate_positive_shape(new_shape, context="LazyBag")
        if prod(new_shape) != len(self._sources.endpoints):
            raise ValueError(f"cannot reshape LazyBag of shape {self.shape} to {new_shape}")
        return LazyBag(
            self.element_type, new_shape, self._sources, self.graph, self.element_value_type
        )

    def _add(self, node: TensorReshape | TensorSlice, shape: tuple[int, ...]) -> TensorSpec:
        return TensorSpec(OutputRef(self.graph.add_node(node), "value"), shape)

    def _gather(self) -> TensorSpec:
        order = self._sources
        endpoints = order.endpoints
        if order.stride != 1:
            endpoints = order.select(range(len(endpoints)))
        node = TensorGather(endpoints, self.shape, self.element_value_type)
        node_id = self.graph.add_node(node)
        # Share a new gather's tuple across reshapes. Don't retain a discarded duplicate.
        if order.stride != 1 and self.graph.nodes[node_id] is node:
            order.endpoints = endpoints
            order.stride = 1
        return TensorSpec(OutputRef(node_id, "value"), self.shape)

    def _bind(self, spec: TensorSpec) -> None:
        assert isinstance(spec.ref, OutputRef)
        self._spec = spec
        self._tags._bind_to(self.graph.node_state(spec.ref.node_id).tag_set)

    def materialize(self) -> TensorSpec:
        """Gather on first use. Reshapes and slices of neighbouring elements share the gather."""
        if self._spec is None:
            self.graph._check_ambient()
            sources, value_type = self._sources, self.element_value_type
            if sources.storage is None:
                if sources.slice_of is None:
                    sources.storage = self._gather()
                else:
                    bag, source, dims = sources.slice_of
                    node = TensorSlice(source.materialize(), dims, bag.shape, value_type)
                    sources.storage = self._add(node, bag.shape)
                    bag._bind(sources.storage)
                    sources.slice_of = None
            spec = sources.storage
            if spec.shape != self.shape:
                spec = self._add(TensorReshape(spec, self.shape, value_type), self.shape)
            self._bind(spec)
        assert self._spec is not None
        return self._spec
