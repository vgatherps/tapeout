"""Typed tensor handles over shared dense or symbolic data."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Generic, Literal, SupportsIndex, cast, overload

import numpy as np
from typing_extensions import TypeVar

from tapeout.ir.graph import Graph, resolve_graph
from tapeout.ir.nodes import (
    DimIndex,
    GatherSource,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
    _require_tensor_spec,
)
from tapeout.ir.refs import Endpoint, ExternalRef, OutputRef
from tapeout.ir.tags import Tags
from tapeout.ir.tensor_view import tensor_view
from tapeout.registry.structural import ValueType
from tapeout.types.edge import Edge, _resolve_value_type, ensure_same_graph
from tapeout.types.elementwise import Elementwise, _apply_method
from tapeout.types.lazy_bag import LazyBag, _ScalarInput, _Sources, _TensorData
from tapeout.types.links import PLAIN, Event, External, Value
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.slice_utils import compute_output_shape, normalize_indices

Elem = TypeVar("Elem", covariant=True, bound=Scalar[Value])
Shape = TypeVar("Shape", covariant=True, bound=tuple[int, ...], default=tuple[int, ...])
L = TypeVar("L", covariant=True, bound=Value, default=Value)


def _check_positive_int_dim(dim: Any, *, context: str) -> int:
    if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)):
        raise TypeError(f"{context} dimensions must be ints (not bool), got {type(dim).__name__}")
    val = int(dim)
    if val < 1:
        raise ValueError(f"{context} dimensions must be >= 1, got {val}")
    return val


class ViewAccessor(Generic[Elem, Shape]):
    """Zero-copy contiguous slice accessor exposed via ``tensor.view[...]``."""

    def __init__(self, tensor: Tensor[Elem, Shape, Any]) -> None:
        self._tensor: Tensor[Elem, Shape, Any] = tensor

    @overload
    def __getitem__(self: ViewAccessor[Elem, tuple[int]], index: SupportsIndex) -> Elem: ...

    @overload
    def __getitem__(
        self: ViewAccessor[Elem, tuple[int]], index: slice
    ) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def __getitem__(
        self: ViewAccessor[Elem, tuple[int]], index: tuple[slice, None] | tuple[None, slice] | None,
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    @overload
    def __getitem__(
        self: ViewAccessor[Elem, tuple[int, int]], index: tuple[SupportsIndex, SupportsIndex]
    ) -> Elem: ...

    @overload
    def __getitem__(
        self: ViewAccessor[Elem, tuple[int, int]],
        index: tuple[slice, SupportsIndex] | tuple[SupportsIndex, slice] | SupportsIndex,
    ) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def __getitem__(
        self: ViewAccessor[Elem, tuple[int, int]],
        index: tuple[slice, slice] | slice,
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    @overload
    def __getitem__(
        self,
        index: SupportsIndex | slice | tuple[SupportsIndex | slice | None, ...],
    ) -> Elem | Tensor[Elem, tuple[int, ...], Value]: ...

    def __getitem__(self, index: Any) -> Any:
        return self._tensor._slice(index, require_contiguous=True)


class Tensor(Edge[L], Elementwise[Elem, Shape], Generic[Elem, Shape, L]):
    """A 1D or 2D handle with its own binding and tags over shared tensor data."""

    __array_ufunc__ = None

    @overload
    def __init__(
        self: Tensor[Elem, Shape, Value],
        element_type: type[ScalarFactory[Elem]],
        graph: Graph,
        *,
        spec: TensorSpec | None = None,
        bag: LazyBag[Elem] | None = None,
        tags: Tags | None = None,
        element_value_type: ValueType | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Tensor[Elem, Shape, Event],
        element_type: type[ScalarFactory[Elem]],
        graph: Graph,
        *,
        spec: TensorSpec,
        _binding: Event,
        tags: Tags | None = None,
    ) -> None: ...

    @overload
    def __init__(self: Tensor[Elem, Shape, Value], *, _data: _TensorData[Elem]) -> None: ...

    @overload
    def __init__(self, *, _data: _TensorData[Elem], _binding: L) -> None: ...

    def __init__(
        self: Tensor[Elem, Shape, Value],
        element_type: type[ScalarFactory[Elem]] | None = None,
        graph: Graph | None = None,
        *,
        _data: _TensorData[Elem] | None = None,
        _binding: Value = PLAIN,
        spec: TensorSpec | None = None,
        bag: LazyBag[Elem] | None = None,
        tags: Tags | None = None,
        element_value_type: ValueType | None = None,
    ) -> None:
        resolve_graph(_data.graph if _data is not None else graph)
        if _data is not None:
            data = _data
        elif bag is not None:
            if graph is not bag.graph:
                raise ValueError("cannot combine a LazyBag with a different Graph")
            if element_type is not bag.element_type or (
                element_value_type is not None and element_value_type != bag.element_value_type
            ):
                raise TypeError("Tensor element type does not match its LazyBag")
            if spec is not None and spec != bag._spec:
                raise ValueError("Tensor spec does not match the realized LazyBag")
            data = bag
        else:
            if graph is None or spec is None or element_type is None:
                raise ValueError("Tensor requires an element type, a graph and a data spec")
            cls_obj: object = element_type
            if not (isinstance(cls_obj, type) and issubclass(cls_obj, Scalar)):
                raise TypeError(f"Tensor requires a Scalar subclass, got {element_type!r}")
            _require_tensor_spec(spec, "Tensor")
            value_type = _resolve_value_type(
                graph, spec.ref, element_type.type_name(), element_value_type
            )
            data = _TensorData(element_type, graph, spec.shape, value_type, spec)
        self._data = data
        if isinstance(data, LazyBag):
            if tags is not None:
                data._tags.attach(tags)
            super().__init__(_binding, data.graph, data._tags, tags=tags)
        else:
            assert data._spec is not None
            super().__init__(_binding, data.graph, data._spec.ref, tags=tags)

    @staticmethod
    def _declare_external[E: Scalar[Value], D: tuple[int, ...]](
        element_type: type[ScalarFactory[E]],
        graph: Graph,
        name: str,
        shape: D,
        value_type: ValueType,
    ) -> Tensor[E, D, External]:
        decl = graph.declare_tensor_external(name, value_type, shape)
        assert decl.shape is not None
        endpoint = ExternalRef(decl.name)
        spec = TensorSpec(ref=endpoint, shape=decl.shape)
        data = _TensorData(element_type, graph, decl.shape, decl.value_type, spec)
        return Tensor(_data=data, _binding=External(endpoint))

    @classmethod
    def type_name(cls) -> str:
        return "Tensor"

    @property
    def element_type(self) -> type[ScalarFactory[Elem]]:
        return self._data.element_type

    if TYPE_CHECKING:
        # Dynamic library methods don't implement Python protocols.
        __iter__: None
        __setitem__: None
        __delitem__: None
        __contains__: None
        __round__: None

    def __getattr__(self, name: str) -> Callable[..., Tensor[Any, Shape]]:
        if name.startswith("_"):
            raise AttributeError(name)
        element = cast(type[Scalar[Any]], self.element_type)
        if name not in element._to_named_methods:
            raise AttributeError(f"Tensor[{element.type_name()}] has no attribute {name!r}")
        return partial(_apply_method, name, self)

    @property
    def element_value_type(self) -> ValueType:
        """Concrete structured element ``ValueType`` (independent of tensor shape)."""
        return self._data.element_value_type

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_lazy(self) -> bool:
        """True if backed only by a ``LazyBag`` (not yet materialized into a graph node)."""
        return self._data._spec is None

    @property
    def has_bag(self) -> bool:
        """True if indexing can select an original source without reading the gather."""
        return isinstance(self._data, LazyBag)

    @property
    def spec(self) -> TensorSpec:
        return self.materialize()

    @property
    def _to_data(self) -> Endpoint:
        return self.materialize().ref

    @property
    def view(self) -> ViewAccessor[Elem, Shape]:
        return ViewAccessor(self)

    def materialize(self) -> TensorSpec:
        """Realize the shared gather once, keeping symbolic inputs for indexing."""
        if self._data._spec is None:
            assert isinstance(self._data, LazyBag)
            return self._data.materialize()
        return self._data._spec

    def get_unique_names(self) -> tuple[str, ...]:
        return () if self.is_lazy else super().get_unique_names()

    @overload
    def split(self: Tensor[Elem, Shape, Event]) -> Tensor[Elem, Shape, Event]: ...

    @overload
    def split(self) -> Tensor[Elem, Shape, Value]: ...

    def split(self) -> Tensor[Elem, Shape, Value]:
        return Tensor(_data=self._data, _binding=self._split_binding())

    def trigger_like(self, event_source: Edge[Event]) -> Tensor[Elem, Shape, Event]:
        return Tensor(_data=self._data, _binding=self._linked_binding(event_source))

    # ------------------------------------------------------------------
    # Constructors from scalar edges & tensor stacking
    # ------------------------------------------------------------------

    @classmethod
    def from_1d[E: Scalar[Value]](
        cls,
        elements: Sequence[_ScalarInput[E]],
        *,
        element_type: type[ScalarFactory[E]] | None = None,
    ) -> Tensor[E, tuple[int], Value]:
        """Assemble a 1D lazy tensor from a non-empty sequence of scalar edges."""
        if not elements:
            raise ValueError("Tensor.from_1d requires at least one element")
        bag = LazyBag._assemble(elements[0], elements, (len(elements),), element_type)
        return Tensor(_data=bag)

    @classmethod
    def from_2d[E: Scalar[Value]](
        cls,
        rows: Sequence[Sequence[_ScalarInput[E]]],
        *,
        element_type: type[ScalarFactory[E]] | None = None,
    ) -> Tensor[E, tuple[int, int], Value]:
        """Assemble a 2D lazy tensor from row-major nested sequences (stored column-major)."""
        if not rows or not rows[0]:
            raise ValueError("Tensor.from_2d requires non-empty rows and columns")
        n_rows = len(rows)
        n_cols = len(rows[0])
        for r_idx, row in enumerate(rows):
            if len(row) != n_cols:
                raise ValueError(
                    f"ragged 2D input at row {r_idx}: expected length {n_cols}, got {len(row)}"
                )
        elements = (row[c] for c in range(n_cols) for row in rows)
        bag = LazyBag._assemble(rows[0][0], elements, (n_rows, n_cols), element_type)
        return Tensor(_data=bag)

    def _element_at(self, row: int, col: int) -> GatherSource:
        if isinstance(self._data, LazyBag):
            return self._data._at(row, col)
        indices = (row,) if self.ndim == 1 else (row, col)
        return TensorIndex(self.spec, indices, self.element_value_type)

    def _elements_col_major(self) -> Iterator[GatherSource]:
        rows, cols = self.shape if self.ndim == 2 else (self.shape[0], 1)
        for col in range(cols):
            for row in range(rows):
                yield self._element_at(row, col)

    @overload
    @classmethod
    def hstack[E: Scalar[Value]](
        cls, tensors: Sequence[Tensor[E, tuple[int], Any]]
    ) -> Tensor[E, tuple[int], Value]: ...

    @overload
    @classmethod
    def hstack[E: Scalar[Value]](
        cls, tensors: Sequence[Tensor[E, tuple[int, int], Any]]
    ) -> Tensor[E, tuple[int, int], Value]: ...

    @classmethod
    def hstack[E: Scalar[Value]](
        cls, tensors: Sequence[Tensor[E, Any, Any]]
    ) -> Tensor[E, Any, Value]:
        """Concatenate 1D tensors end-to-end or 2D tensors horizontally (along columns)."""
        if not tensors:
            raise ValueError("Tensor.hstack requires at least one tensor")
        g = ensure_same_graph(*tensors)
        elem_cls = tensors[0].element_type
        elem_vt = tensors[0].element_value_type
        ndim = tensors[0].ndim
        for t in tensors[1:]:
            if t.element_type is not elem_cls or t.element_value_type != elem_vt:
                raise TypeError(
                    f"Tensor.hstack element type mismatch: {elem_vt.format_display()} vs "
                    f"{t.element_value_type.format_display()}"
                )
            if t.ndim != ndim:
                raise ValueError(f"Tensor.hstack rank mismatch: {ndim} vs {t.ndim}")

        if ndim == 1:
            shape: tuple[int, ...] = (sum(t.shape[0] for t in tensors),)
        else:
            n_rows = tensors[0].shape[0]
            for t in tensors[1:]:
                if t.shape[0] != n_rows:
                    raise ValueError(
                        f"Tensor.hstack requires matching row count {n_rows}, got {t.shape}"
                    )
            shape = (n_rows, sum(t.shape[1] for t in tensors))
        sources = _Sources.gather(g, (ep for t in tensors for ep in t._elements_col_major()))
        return Tensor(_data=LazyBag(elem_cls, shape, sources, g, elem_vt))

    @classmethod
    def vstack[E: Scalar[Value]](
        cls, tensors: Sequence[Tensor[E, Any, Any]]
    ) -> Tensor[E, tuple[int, int], Value]:
        """Stack 1D (as rows) or 2D tensors vertically (along rows) into a 2D tensor."""
        if not tensors:
            raise ValueError("Tensor.vstack requires at least one tensor")
        g = ensure_same_graph(*tensors)
        elem_cls = tensors[0].element_type
        elem_vt = tensors[0].element_value_type
        n_cols = tensors[0].shape[-1]
        total_rows = 0
        for t in tensors:
            if t.element_type is not elem_cls or t.element_value_type != elem_vt:
                raise TypeError(
                    f"Tensor.vstack element type mismatch: {elem_vt.format_display()} vs "
                    f"{t.element_value_type.format_display()}"
                )
            if t.shape[-1] != n_cols:
                raise ValueError(
                    f"Tensor.vstack requires matching column count {n_cols}, got {t.shape}"
                )
            total_rows += 1 if t.ndim == 1 else t.shape[0]
        elements = (
            t._element_at(col, 0) if t.ndim == 1 else t._element_at(row, col)
            for col in range(n_cols)
            for t in tensors
            for row in range(1 if t.ndim == 1 else t.shape[0])
        )
        sources = _Sources.gather(g, elements)
        return Tensor(_data=LazyBag(elem_cls, (total_rows, n_cols), sources, g, elem_vt))

    # ------------------------------------------------------------------
    # Indexing, slicing, transpose, reshape, unsqueeze, squeeze
    # ------------------------------------------------------------------

    def _slice(self, index: Any, *, require_contiguous: bool) -> Any:
        raw = index if isinstance(index, tuple) else (index,)
        insert = sum(item is None for item in raw)
        selection = index
        if insert:
            selection = tuple(item for item in raw if item is not None) or (slice(None),)
        dims = normalize_indices(selection, self.shape)
        out_shape = compute_output_shape(dims)
        if insert:
            if not out_shape:
                raise IndexError(f"None needs a tensor result, got a scalar from {index!r}")
            rank = len(out_shape) + insert
            if rank > 2:
                label = repr(index).replace("slice(None, None, None)", "slice(None)")
                raise IndexError(
                    f"index {label} gives {rank} dimensions; tensors have at most 2"
                )
        if insert and out_shape == self.shape and not require_contiguous:
            sliced: Any = self
        elif isinstance(self._data, LazyBag):
            result = self._data.slice_by_dims(dims)
            if not isinstance(result, LazyBag):
                return result
            sliced = Tensor(_data=result)
        elif out_shape:
            node = TensorSlice(
                source=self.spec, dims=dims, output_shape=out_shape,
                element_type=self.element_value_type,
            )
            if (
                require_contiguous
                and tensor_view(self.graph.nodes, node).contiguous_offset() is None
            ):
                raise ValueError(
                    f"non-contiguous slice {index!r} on shape {self.shape} cannot be a "
                    f"zero-copy view; use tensor[...] instead of tensor.view[...]"
                )
            sliced = Tensor(_data=self._view_data(node, out_shape))
        else:
            indices = tuple(d.index for d in dims if isinstance(d, DimIndex))
            index_node = TensorIndex(self.spec, indices, self.element_value_type)
            endpoint = OutputRef(self._graph.add_node(index_node), "element")
            return self.element_type._make_value(
                endpoint, self._graph, value_type=self.element_value_type
            )
        if insert:
            # Only a vector and one new axis can fit. Integer indices drop their axes.
            first = next(item for item in raw if item is None or isinstance(item, slice))
            return sliced.unsqueeze(0 if first is None else 1)
        return sliced

    def _dense_data(self, spec: TensorSpec) -> _TensorData[Elem]:
        return _TensorData(
            self.element_type, self._graph, spec.shape, self.element_value_type, spec
        )

    def _view_data(
        self, node: TensorSlice | TensorTranspose | TensorReshape, shape: tuple[int, ...]
    ) -> _TensorData[Elem]:
        ref = OutputRef(node_id=self._graph.add_node(node), port="value")
        return self._dense_data(TensorSpec(ref, shape))

    @overload
    def __getitem__(self: Tensor[Elem, tuple[int], Any], index: SupportsIndex) -> Elem: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int], Any], index: slice
    ) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int], Any], index: tuple[slice, None] | tuple[None, slice] | None,
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int, int], Any], index: tuple[SupportsIndex, SupportsIndex]
    ) -> Elem: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int, int], Any],
        index: tuple[slice, SupportsIndex] | tuple[SupportsIndex, slice] | SupportsIndex,
    ) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int, int], Any],
        index: tuple[slice, slice] | slice,
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    @overload
    def __getitem__(
        self,
        index: SupportsIndex | slice | tuple[SupportsIndex | slice | None, ...],
    ) -> Elem | Tensor[Elem, tuple[int, ...], Value]: ...

    def __getitem__(self, index: Any) -> Any:
        return self._slice(index, require_contiguous=False)

    def _dense_transpose(self) -> _TensorData[Elem]:
        spec = self.spec
        shape = (self.shape[1], self.shape[0])
        if isinstance(spec.ref, OutputRef) and spec.ref.port == "value":
            node = self.graph.nodes[spec.ref.node_id]
            if isinstance(node, TensorTranspose):
                if spec.shape != node.output_shape or shape != node.source.shape:
                    raise ValueError(
                        f"inconsistent TensorTranspose shape: {node.source.shape} -> "
                        f"{node.output_shape}, got {spec.shape}"
                    )
                return self._dense_data(node.source)
        return self._view_data(
            TensorTranspose(spec, (1, 0), shape, self.element_value_type), shape
        )

    @property
    def T(self: Tensor[Elem, tuple[int, int], Any]) -> Tensor[Elem, tuple[int, int], Value]:
        """Swap axes. The inverse recovers the source data, never its binding or tags."""
        if self.ndim != 2:
            raise ValueError(f"transpose requires a 2D tensor, got shape {self.shape}")
        source = self._data
        data = source._transpose
        if data is None:
            data = source.transpose() if isinstance(source, LazyBag) else self._dense_transpose()
            data._transpose = source
            source._transpose = data
        return Tensor(_data=data)

    def _dense_reshape(self, shape: tuple[int, ...]) -> _TensorData[Elem]:
        source = self.spec
        while isinstance(source.ref, OutputRef) and source.ref.port == "value":
            node = self.graph.nodes[source.ref.node_id]
            if not isinstance(node, TensorReshape):
                break
            if source.shape != node.shape:
                raise ValueError(f"expected TensorReshape shape {node.shape}, got {source.shape}")
            source = node.source
        if shape == source.shape:
            return self._dense_data(source)
        return self._view_data(TensorReshape(source, shape, self.element_value_type), shape)

    @overload
    def reshape(self, d0: SupportsIndex, /) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def reshape(
        self, d0: SupportsIndex, d1: SupportsIndex, /
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    @overload
    def reshape(self, shape: tuple[SupportsIndex], /) -> Tensor[Elem, tuple[int], Value]: ...

    @overload
    def reshape(
        self, shape: tuple[SupportsIndex, SupportsIndex], /
    ) -> Tensor[Elem, tuple[int, int], Value]: ...

    def reshape(self, *args: Any) -> Any:
        raw_shape: tuple[Any, ...] = (
            args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        )
        if len(raw_shape) not in (1, 2):
            raise ValueError(f"reshape supports 1D or 2D targets, got {raw_shape}")
        new_shape = tuple(_check_positive_int_dim(d, context="reshape") for d in raw_shape)
        if math.prod(new_shape) != math.prod(self.shape):
            raise ValueError(
                f"cannot reshape tensor of shape {self.shape} ({math.prod(self.shape)} elements) "
                f"to {new_shape} ({math.prod(new_shape)} elements)"
            )
        if new_shape == self.shape:
            return Tensor(_data=self._data)
        shapes = self._data._reshapes
        if shapes is not None and new_shape in shapes:
            return Tensor(_data=shapes[new_shape])

        data = (
            self._data.reshape(new_shape)
            if isinstance(self._data, LazyBag)
            else self._dense_reshape(new_shape)
        )
        if shapes is None:
            shapes = {self.shape: self._data}
            self._data._reshapes = shapes
        shapes[new_shape] = data
        data._reshapes = shapes
        return Tensor(_data=data)

    def unsqueeze(
        self: Tensor[Elem, tuple[int], Any], axis: Literal[0, 1]
    ) -> Tensor[Elem, tuple[int, int], Value]:
        """Promote 1D ``(N,)`` to 2D: ``(1, N)`` for ``axis=0`` or ``(N, 1)`` for ``axis=1``."""
        if self.ndim != 1:
            raise ValueError(f"unsqueeze requires a 1D tensor, got shape {self.shape}")
        if axis == 0:
            return self.reshape(1, self.shape[0])
        if axis == 1:
            return self.reshape(self.shape[0], 1)
        raise ValueError(f"unsqueeze axis must be 0 or 1, got {axis!r}")

    def squeeze(
        self: Tensor[Elem, tuple[int, int], Any], axis: Literal[0, 1] | None = None
    ) -> Tensor[Elem, tuple[int], Value]:
        """Remove a size-1 dimension from a 2D tensor, returning a 1D tensor."""
        if self.ndim != 2:
            raise ValueError(f"squeeze requires a 2D tensor, got shape {self.shape}")
        rows, cols = self.shape
        if axis is None:
            if rows == 1:
                return self.reshape(cols)
            if cols == 1:
                return self.reshape(rows)
            raise ValueError(f"cannot squeeze shape {self.shape}: no dimension of size 1")
        if axis == 0:
            if rows != 1:
                raise ValueError(f"cannot squeeze axis 0 of shape {self.shape}")
            return self.reshape(cols)
        if axis == 1:
            if cols != 1:
                raise ValueError(f"cannot squeeze axis 1 of shape {self.shape}")
            return self.reshape(rows)
        raise ValueError(f"squeeze axis must be 0, 1, or None, got {axis!r}")


def event_tensor[E: Scalar[Value], D: tuple[int, ...]](
    graph: Graph,
    node_id: int,
    port: str,
    element_type: type[ScalarFactory[E]],
    shape: D,
    *,
    tags: Tags | None = None,
) -> Tensor[E, D, Event]:
    ref = OutputRef(node_id=node_id, port=port)
    return Tensor(
        element_type, graph, spec=TensorSpec(ref=ref, shape=shape), _binding=Event(ref), tags=tags
    )


# Python 3.12-compatible generic rank aliases (element type is always open!)
_E = TypeVar("_E", bound=Scalar[Value])
_L = TypeVar("_L", bound=Value, default=Value)

Tensor1D = Tensor[_E, tuple[int], _L]
Tensor2D = Tensor[_E, tuple[int, int], _L]
