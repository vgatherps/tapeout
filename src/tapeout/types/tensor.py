"""Open-set covariant Tensor[Elem, Shape, L] with State-3 LazyBag retention and views."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, SupportsIndex, overload

import numpy as np
from typing_extensions import TypeVar

from tapeout.ir.nodes import (
    DimIndex,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.ir.tags import Tags
from tapeout.registry.structural import ValueType
from tapeout.types.edge import Edge, ensure_same_graph
from tapeout.types.lazy_bag import LazyBag
from tapeout.types.links import Event, Value
from tapeout.types.scalar import Scalar, ScalarFactory
from tapeout.types.slice_utils import (
    compute_output_shape,
    is_contiguous_col_major,
    normalize_indices,
)

if TYPE_CHECKING:
    from tapeout.ir.graph import Graph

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


def _infer_spec_element_type(graph: Graph, spec: TensorSpec) -> ValueType | None:
    """Recover concrete element ``ValueType`` from the graph node/external backing ``spec``."""
    ep = data_of(spec.ref)
    if isinstance(ep, ExternalRef):
        ext = graph.externals.get(ep.name)
        return ext.value_type if ext is not None else None
    node = graph.nodes.get(ep.node_id)
    if isinstance(node, (TensorGather, TensorSlice, TensorReshape, TensorTranspose)):
        return node.element_type
    if isinstance(node, NodeCall):
        return graph.output_type(ep.node_id, ep.port)
    return None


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
        index: SupportsIndex | slice | tuple[SupportsIndex | slice, ...],
    ) -> Elem | Tensor[Elem, tuple[int, ...], Value]: ...

    def __getitem__(self, index: Any) -> Any:
        return self._tensor._slice(index, require_contiguous=True)


class Tensor(Edge[L], Generic[Elem, Shape, L]):
    """Typed 1D/2D tensor edge over ANY generated ``Scalar`` element type.

    - Symbolic ``LazyBag`` tensors slice, transpose, and reshape with zero graph nodes.
    - Calling ``materialize()`` emits a ``TensorGather`` node, attaches accumulated tags,
      and **retains** the ``LazyBag`` (State 3) so subsequent indexing stays zero-node.
    - Calling ``unique_name()`` on a lazy tensor materializes eagerly so ``get_by_unique_name()``
      works immediately with zero deferred name-collision hazards.
    """

    def __init__(
        self,
        element_type: ScalarFactory[Elem],
        graph: Graph,
        *,
        spec: TensorSpec | None = None,
        bag: LazyBag[Elem] | None = None,
        tags: Tags | None = None,
        element_value_type: ValueType | None = None,
    ) -> None:
        cls_obj: object = element_type
        if not (isinstance(cls_obj, type) and issubclass(cls_obj, Scalar)):
            raise TypeError(f"Tensor element_type must be a Scalar subclass, got {element_type!r}")
        if spec is None and bag is None:
            raise ValueError("Tensor requires at least one of `spec` or `bag`")
        if spec is not None:
            if len(spec.shape) not in (1, 2):
                raise ValueError(f"Tensor supports positive 1D/2D shapes, got {spec.shape}")
            norm_shape = tuple(_check_positive_int_dim(d, context="Tensor") for d in spec.shape)
            if bag is not None and bag.shape != norm_shape:
                raise ValueError(f"spec shape {norm_shape} does not match bag shape {bag.shape}")
            super().__init__(spec.ref, graph, tags=tags)
            self._shape: tuple[int, ...] = norm_shape
        else:
            assert bag is not None
            super().__init__(None, graph, tags=tags)
            self._shape = bag.shape

        if bag is not None:
            bag_vt = bag.resolved_element_value_type
            if element_value_type is not None and element_value_type != bag_vt:
                raise TypeError(
                    f"Tensor element_value_type {element_value_type.format_display()!r} does not "
                    f"match LazyBag element type {bag_vt.format_display()!r}"
                )
            resolved_elem = bag_vt
        else:
            assert spec is not None
            inferred = _infer_spec_element_type(graph, spec)
            if element_value_type is not None:
                if inferred is not None and inferred != element_value_type:
                    raise TypeError(
                        f"Tensor element_value_type {element_value_type.format_display()!r} does "
                        f"not match backing graph type {inferred.format_display()!r}"
                    )
                resolved_elem = element_value_type
            elif inferred is not None:
                resolved_elem = inferred
            else:
                resolved_elem = ValueType.plain(element_type.type_name())

        if resolved_elem.family != element_type.type_name():
            raise TypeError(
                f"Tensor element factory {element_type.type_name()!r} does not match "
                f"backing element type {resolved_elem.format_display()!r}"
            )

        self._element_type: ScalarFactory[Elem] = element_type
        self._element_value_type: ValueType = resolved_elem
        self._spec: TensorSpec | None = spec
        self._bag: LazyBag[Elem] | None = bag

    @classmethod
    def type_name(cls) -> str:
        return "Tensor"

    @property
    def element_type(self) -> ScalarFactory[Elem]:
        return self._element_type

    @property
    def element_value_type(self) -> ValueType:
        """Concrete structured element ``ValueType`` (independent of tensor shape)."""
        return self._element_value_type

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def is_lazy(self) -> bool:
        """True if backed only by a ``LazyBag`` (not yet materialized into a graph node)."""
        return self._spec is None and self._bag is not None

    @property
    def has_bag(self) -> bool:
        """True if symbolic scalar elements are available (either lazy or State-3 materialized)."""
        return self._bag is not None

    @property
    def spec(self) -> TensorSpec:
        return self.materialize()

    @property
    def ref(self) -> Link:
        return self.materialize().ref

    @property
    def view(self) -> ViewAccessor[Elem, Shape]:
        return ViewAccessor(self)

    def materialize(self) -> TensorSpec:
        """Materialize a ``LazyBag`` into a ``TensorGather`` node while retaining ``_bag``."""
        if self._spec is not None:
            return self._spec
        assert self._bag is not None
        node_id, spec = self._bag.materialize()
        self._spec = spec
        self._ref = spec.ref
        self._graph.node_state(node_id).tag_set.attach(self._tags)
        return spec

    def unique_name(self, name: str) -> Self:
        """Assign a unique name to this tensor's node (materializes eagerly if lazy)."""
        self.materialize()
        return super().unique_name(name)

    def split(self) -> Self:
        return type(self)(
            self._element_type,
            self._graph,
            spec=self._spec,
            bag=self._bag,
            element_value_type=self._element_value_type,
        )

    def trigger_like(self, event_source: Edge[Event]) -> Tensor[Elem, Shape, Event]:
        """Validate ``event_source`` BEFORE materializing, then bind its trigger to this tensor."""
        ensure_same_graph(self, event_source)
        src_ref = event_source.ref
        if isinstance(src_ref, EventRef):
            trigger = src_ref.trigger
        elif isinstance(src_ref, ExternalRef):
            trigger = src_ref
        else:
            raise TypeError(
                "trigger_like() requires an event or external edge, got an untriggered OutputRef"
            )
        spec = self.materialize()
        linked_ref = EventRef(trigger=trigger, data=data_of(spec.ref))
        return Tensor(
            self._element_type,
            self._graph,
            spec=TensorSpec(ref=linked_ref, shape=spec.shape),
            bag=self._bag,
            element_value_type=self._element_value_type,
        )

    # ------------------------------------------------------------------
    # Constructors from scalar edges & tensor stacking
    # ------------------------------------------------------------------

    @classmethod
    def from_1d[E: Scalar[Value]](
        cls,
        elements: Sequence[E],
        *,
        element_type: ScalarFactory[E] | None = None,
    ) -> Tensor[E, tuple[int], Value]:
        """Assemble a 1D lazy tensor from a non-empty sequence of scalar edges."""
        if not elements:
            raise ValueError("Tensor.from_1d requires at least one element")
        for elem in elements:
            if not isinstance(elem, Scalar):
                raise TypeError(
                    f"Tensor.from_1d elements must be Scalar edges, got {type(elem).__name__}"
                )
        g = ensure_same_graph(*elements)
        elem_cls: Any = element_type if element_type is not None else type(elements[0])
        elem_vt = elements[0].value_type
        for elem in elements:
            if type(elem) is not elem_cls:
                raise TypeError(
                    f"mixed element types in Tensor.from_1d: expected {elem_cls.__name__}, "
                    f"got {type(elem).__name__}"
                )
            if elem.value_type != elem_vt:
                raise TypeError(
                    f"mixed element types in Tensor.from_1d: expected {elem_vt.format_display()}, "
                    f"got {elem.value_type.format_display()}"
                )
        bag: LazyBag[E] = LazyBag(elem_cls, (len(elements),), tuple(elements), g, elem_vt)
        return Tensor(elem_cls, g, bag=bag, element_value_type=elem_vt)

    @classmethod
    def from_2d[E: Scalar[Value]](
        cls,
        rows: Sequence[Sequence[E]],
        *,
        element_type: ScalarFactory[E] | None = None,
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
        col_major: list[E] = []
        for c in range(n_cols):
            for r in range(n_rows):
                item = rows[r][c]
                if not isinstance(item, Scalar):
                    raise TypeError(
                        f"Tensor.from_2d elements must be Scalar edges, got {type(item).__name__}"
                    )
                col_major.append(item)
        g = ensure_same_graph(*col_major)
        elem_cls: Any = element_type if element_type is not None else type(col_major[0])
        elem_vt = col_major[0].value_type
        for elem in col_major:
            if type(elem) is not elem_cls:
                raise TypeError(
                    f"mixed element types in Tensor.from_2d: expected {elem_cls.__name__}, "
                    f"got {type(elem).__name__}"
                )
            if elem.value_type != elem_vt:
                raise TypeError(
                    f"mixed element types in Tensor.from_2d: expected {elem_vt.format_display()}, "
                    f"got {elem.value_type.format_display()}"
                )
        bag: LazyBag[E] = LazyBag(elem_cls, (n_rows, n_cols), tuple(col_major), g, elem_vt)
        return Tensor(elem_cls, g, bag=bag, element_value_type=elem_vt)

    def _elements_col_major(self) -> tuple[Elem, ...]:
        """Return column-major scalar elements (via ``_bag`` or ``TensorIndex``)."""
        if self._bag is not None:
            return self._bag.elements
        if self.ndim == 1:
            return tuple(self._slice(i, require_contiguous=False) for i in range(self._shape[0]))
        rows, cols = self._shape
        return tuple(
            self._slice((r, c), require_contiguous=False)
            for c in range(cols)
            for r in range(rows)
        )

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
            elems: list[E] = []
            for t in tensors:
                elems.extend(t._elements_col_major())
            return Tensor(
                elem_cls,
                g,
                bag=LazyBag(elem_cls, (len(elems),), tuple(elems), g, elem_vt),
                element_value_type=elem_vt,
            )

        n_rows = tensors[0].shape[0]
        total_cols = 0
        elems_2d: list[E] = []
        for t in tensors:
            if t.shape[0] != n_rows:
                raise ValueError(
                    f"Tensor.hstack requires matching row count {n_rows}, got {t.shape}"
                )
            total_cols += t.shape[1]
            elems_2d.extend(t._elements_col_major())
        return Tensor(
            elem_cls,
            g,
            bag=LazyBag(elem_cls, (n_rows, total_cols), tuple(elems_2d), g, elem_vt),
            element_value_type=elem_vt,
        )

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
        normalized: list[tuple[int, int, tuple[E, ...]]] = []
        for t in tensors:
            if t.element_type is not elem_cls or t.element_value_type != elem_vt:
                raise TypeError(
                    f"Tensor.vstack element type mismatch: {elem_vt.format_display()} vs "
                    f"{t.element_value_type.format_display()}"
                )
            if t.ndim == 1:
                normalized.append((1, t.shape[0], t._elements_col_major()))
            else:
                normalized.append((t.shape[0], t.shape[1], t._elements_col_major()))

        n_cols = normalized[0][1]
        for r_count, c_count, _ in normalized:
            if c_count != n_cols:
                raise ValueError(
                    f"Tensor.vstack requires matching column count {n_cols}, "
                    f"got ({r_count}, {c_count})"
                )

        total_rows = sum(r_count for r_count, _, _ in normalized)
        col_major: list[E] = []
        for c in range(n_cols):
            for r_count, _, elems in normalized:
                offset = c * r_count
                col_major.extend(elems[offset : offset + r_count])
        return Tensor(
            elem_cls,
            g,
            bag=LazyBag(elem_cls, (total_rows, n_cols), tuple(col_major), g, elem_vt),
            element_value_type=elem_vt,
        )

    # ------------------------------------------------------------------
    # Indexing, slicing, transpose, reshape, unsqueeze, squeeze
    # ------------------------------------------------------------------

    def _slice(self, index: Any, *, require_contiguous: bool) -> Any:
        dims = normalize_indices(index, self._shape)
        if require_contiguous and not is_contiguous_col_major(self._shape, dims):
            raise ValueError(
                f"non-contiguous slice {index!r} on shape {self._shape} cannot be a "
                f"zero-copy view; use tensor[...] instead of tensor.view[...]"
            )

        # State 3: if symbolic bag is available, resolve symbolically with zero graph nodes!
        if self._bag is not None:
            result = self._bag.slice_by_dims(dims)
            if isinstance(result, LazyBag):
                return Tensor(
                    self._element_type,
                    self._graph,
                    bag=result,
                    element_value_type=self._element_value_type,
                )
            return result

        spec = self.materialize()
        out_shape = compute_output_shape(dims)
        if len(out_shape) == 0:
            indices = tuple(d.index for d in dims if isinstance(d, DimIndex))
            idx_node = TensorIndex(
                source=spec,
                indices=indices,
                element_type=self._element_value_type,
            )
            nid = self._graph.add_node(idx_node)
            return self._element_type._make_value(
                OutputRef(node_id=nid, port="element"),
                self._graph,
                value_type=self._element_value_type,
            )

        slice_node = TensorSlice(
            source=spec,
            dims=dims,
            output_shape=out_shape,
            element_type=self._element_value_type,
        )
        nid = self._graph.add_node(slice_node)
        return Tensor(
            self._element_type,
            self._graph,
            spec=TensorSpec(ref=OutputRef(node_id=nid, port="value"), shape=out_shape),
            element_value_type=self._element_value_type,
        )

    @overload
    def __getitem__(self: Tensor[Elem, tuple[int], Any], index: SupportsIndex) -> Elem: ...

    @overload
    def __getitem__(
        self: Tensor[Elem, tuple[int], Any], index: slice
    ) -> Tensor[Elem, tuple[int], Value]: ...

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
        index: SupportsIndex | slice | tuple[SupportsIndex | slice, ...],
    ) -> Elem | Tensor[Elem, tuple[int, ...], Value]: ...

    def __getitem__(self, index: Any) -> Any:
        return self._slice(index, require_contiguous=False)

    @property
    def T(self: Tensor[Elem, tuple[int, int], Any]) -> Tensor[Elem, tuple[int, int], Value]:
        """2D transpose view; folds ``t.T.T -> t`` without emitting a redundant IR node."""
        if len(self._shape) != 2:
            raise ValueError(f"transpose requires a 2D tensor, got shape {self._shape}")
        if self._bag is not None:
            return Tensor(
                self._element_type,
                self._graph,
                bag=self._bag.transpose(),
                element_value_type=self._element_value_type,
            )

        spec = self.materialize()
        if isinstance(spec.ref, OutputRef):
            prev = self._graph.nodes[spec.ref.node_id]
            if isinstance(prev, TensorTranspose) and prev.axes == (1, 0):
                return Tensor(
                    self._element_type,
                    self._graph,
                    spec=prev.source,
                    element_value_type=self._element_value_type,
                )

        out_shape = (spec.shape[1], spec.shape[0])
        node = TensorTranspose(
            source=spec,
            axes=(1, 0),
            output_shape=out_shape,
            element_type=self._element_value_type,
        )
        nid = self._graph.add_node(node)
        return Tensor(
            self._element_type,
            self._graph,
            spec=TensorSpec(ref=OutputRef(node_id=nid, port="value"), shape=out_shape),
            element_value_type=self._element_value_type,
        )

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
        if math.prod(new_shape) != math.prod(self._shape):
            raise ValueError(
                f"cannot reshape tensor of shape {self._shape} ({math.prod(self._shape)} elements) "
                f"to {new_shape} ({math.prod(new_shape)} elements)"
            )
        if self._bag is not None:
            return Tensor(
                self._element_type,
                self._graph,
                bag=self._bag.reshape(new_shape),
                element_value_type=self._element_value_type,
            )
        if new_shape == self._shape:
            return self
        spec = self.materialize()
        node = TensorReshape(
            source=spec,
            shape=new_shape,
            element_type=self._element_value_type,
        )
        nid = self._graph.add_node(node)
        return Tensor(
            self._element_type,
            self._graph,
            spec=TensorSpec(ref=OutputRef(node_id=nid, port="value"), shape=new_shape),
            element_value_type=self._element_value_type,
        )

    def unsqueeze(
        self: Tensor[Elem, tuple[int], Any], axis: Literal[0, 1]
    ) -> Tensor[Elem, tuple[int, int], Value]:
        """Promote 1D ``(N,)`` to 2D: ``(1, N)`` for ``axis=0`` or ``(N, 1)`` for ``axis=1``."""
        if len(self._shape) != 1:
            raise ValueError(f"unsqueeze requires a 1D tensor, got shape {self._shape}")
        if axis == 0:
            return self.reshape(1, self._shape[0])
        if axis == 1:
            return self.reshape(self._shape[0], 1)
        raise ValueError(f"unsqueeze axis must be 0 or 1, got {axis!r}")

    def squeeze(
        self: Tensor[Elem, tuple[int, int], Any], axis: Literal[0, 1] | None = None
    ) -> Tensor[Elem, tuple[int], Value]:
        """Remove a size-1 dimension from a 2D tensor, returning a 1D tensor."""
        if len(self._shape) != 2:
            raise ValueError(f"squeeze requires a 2D tensor, got shape {self._shape}")
        rows, cols = self._shape
        if axis is None:
            if rows == 1:
                return self.reshape(cols)
            if cols == 1:
                return self.reshape(rows)
            raise ValueError(f"cannot squeeze shape {self._shape}: no dimension of size 1")
        if axis == 0:
            if rows != 1:
                raise ValueError(f"cannot squeeze axis 0 of shape {self._shape}")
            return self.reshape(cols)
        if axis == 1:
            if cols != 1:
                raise ValueError(f"cannot squeeze axis 1 of shape {self._shape}")
            return self.reshape(rows)
        raise ValueError(f"squeeze axis must be 0, 1, or None, got {axis!r}")


# Python 3.12-compatible generic rank aliases (element type is always open!)
_E = TypeVar("_E", bound=Scalar[Value])
_L = TypeVar("_L", bound=Value, default=Value)

Tensor1D = Tensor[_E, tuple[int], _L]
Tensor2D = Tensor[_E, tuple[int, int], _L]
