"""Tensor data shared by handles, including symbolic column-major scalar inputs."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Generic, Protocol

from typing_extensions import TypeVar

from tapeout.ir.nodes import DimIndex, DimSpec, TensorGather, TensorSpec, _validate_positive_shape
from tapeout.ir.refs import Endpoint, OutputRef
from tapeout.ir.tags import TagSet
from tapeout.registry.structural import ValueType
from tapeout.types.links import Value
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.slice_utils import compute_output_shape, normalize_indices

if TYPE_CHECKING:
    from tapeout.ir.graph import Graph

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


@dataclass(frozen=True, slots=True)
class _Sources:
    """Validated endpoints. A transpose changes their layout, not the tuple."""

    endpoints: tuple[Endpoint, ...]
    transposed: bool = False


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
            _validate_positive_shape(shape, context="LazyBag")
            value_type = element_value_type

            def endpoints() -> Iterator[Endpoint]:
                nonlocal value_type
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
                    yield elem._to_data

            sources = _Sources(tuple(endpoints()))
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
        return LazyBag(factory, shape, elements, first.graph, first.value_type)

    def _at(self, row: int, col: int = 0) -> Endpoint:
        if self._sources.transposed:
            return self._sources.endpoints[row * self.shape[1] + col]
        return self._sources.endpoints[col * self.shape[0] + row]

    def at(self, *indices: int) -> E:
        if len(indices) != len(self.shape):
            raise IndexError(f"expected {len(self.shape)} indices, got {len(indices)}")
        dims = normalize_indices(indices, self.shape)
        if not all(isinstance(dim, DimIndex) for dim in dims):
            raise TypeError("LazyBag.at requires an integer index for every axis")
        return self._value_at(dims)

    def _value_at(self, dims: tuple[DimSpec, ...]) -> E:
        ref = self._at(*(d.index for d in dims if isinstance(d, DimIndex)))
        return self.element_type._make_value(ref, self.graph, value_type=self.element_value_type)

    def _select(self, rows: range, cols: range) -> tuple[Endpoint, ...]:
        return tuple(self._at(row, col) for col in cols for row in rows)

    def _column_major(self) -> _Sources:
        # Gather and all reshapes of this orientation share one ordered tuple.
        if self._sources.transposed:
            self._sources = _Sources(self._select(range(self.shape[0]), range(self.shape[1])))
        return self._sources

    def slice_by_dims(self, dims: tuple[DimSpec, ...]) -> E | LazyBag[E]:
        shape = compute_output_shape(dims)
        if not shape:
            return self._value_at(dims)
        cols = _positions(dims[1]) if len(dims) == 2 else range(1)
        selected = self._select(_positions(dims[0]), cols)
        return LazyBag(
            self.element_type, shape, _Sources(selected), self.graph, self.element_value_type
        )

    def transpose(self) -> LazyBag[E]:
        if len(self.shape) != 2:
            raise ValueError(f"transpose requires a 2D LazyBag, got shape {self.shape}")
        sources = _Sources(self._sources.endpoints, not self._sources.transposed)
        return LazyBag(
            self.element_type, self.shape[::-1], sources, self.graph, self.element_value_type
        )

    def reshape(self, new_shape: tuple[int, ...]) -> LazyBag[E]:
        _validate_positive_shape(new_shape, context="LazyBag")
        if prod(new_shape) != len(self._sources.endpoints):
            raise ValueError(f"cannot reshape LazyBag of shape {self.shape} to {new_shape}")
        return LazyBag(
            self.element_type, new_shape, self._column_major(), self.graph, self.element_value_type
        )

    def materialize(self) -> TensorSpec:
        if self._spec is None:
            node = TensorGather(
                sources=self._column_major().endpoints,
                shape=self.shape,
                element_type=self.element_value_type,
            )
            node_id = self.graph.add_node(node)
            self._spec = TensorSpec(ref=OutputRef(node_id=node_id, port="value"), shape=self.shape)
            self._tags._bind_to(self.graph.node_state(node_id).tag_set)
        return self._spec
