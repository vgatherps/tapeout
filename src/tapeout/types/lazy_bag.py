"""LazyBag: O(N) symbolic column-major collection of scalar edges with zero read-side mutation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic

import numpy as np
from typing_extensions import TypeVar

from tapeout.ir.nodes import DimIndex, DimRange, DimSpec, TensorGather, TensorSpec
from tapeout.ir.refs import OutputRef
from tapeout.registry.structural import ValueType
from tapeout.types.links import Value

if TYPE_CHECKING:
    from tapeout.ir.graph import Graph
    from tapeout.types.scalar import Scalar, ScalarFactory

E = TypeVar("E", covariant=True, bound="Scalar[Value]")


@dataclass(frozen=True)
class LazyBag(Generic[E]):
    """Symbolic 1D/2D column-major collection of scalar edges not yet gathered into a node."""

    element_type: type[ScalarFactory[E]]
    shape: tuple[int, ...]
    elements: tuple[E, ...]
    graph: Graph
    element_value_type: ValueType | None = None

    def __post_init__(self) -> None:
        if len(self.shape) not in (1, 2):
            raise ValueError(f"LazyBag supports rank 1 or 2, got shape {self.shape}")
        for d in self.shape:
            if isinstance(d, (bool, np.bool_)) or not isinstance(d, int) or d < 1:
                raise ValueError(f"LazyBag dimensions must be positive ints, got {self.shape}")
        expected = self.shape[0] if len(self.shape) == 1 else self.shape[0] * self.shape[1]
        if len(self.elements) != expected:
            raise ValueError(
                f"LazyBag shape {self.shape} requires {expected} elements, got {len(self.elements)}"
            )
        resolved = self.element_value_type or self.elements[0].value_type
        for elem in self.elements:
            if elem.value_type != resolved:
                raise TypeError(
                    f"mixed element types in LazyBag: expected {resolved.format_display()}, "
                    f"got {elem.value_type.format_display()}"
                )
        if self.element_value_type is None:
            object.__setattr__(self, "element_value_type", resolved)

    @property
    def resolved_element_value_type(self) -> ValueType:
        return self.element_value_type or ValueType.plain(self.element_type.type_name())

    def at(self, *indices: int) -> E:
        if len(self.shape) == 1:
            if len(indices) != 1:
                raise IndexError(f"expected 1 index for 1D bag, got {len(indices)}")
            return self.elements[indices[0]]
        if len(indices) != 2:
            raise IndexError(f"expected 2 indices for 2D bag, got {len(indices)}")
        r, c = indices
        return self.elements[c * self.shape[0] + r]

    def slice_by_dims(self, dims: tuple[DimSpec, ...]) -> E | LazyBag[E]:
        """Symbolically slice this LazyBag without emitting any graph nodes."""
        if len(self.shape) == 1:
            d0 = dims[0]
            if isinstance(d0, DimIndex):
                return self.elements[d0.index]
            selected = tuple(self.elements[i] for i in range(d0.start, d0.stop, d0.step))
            return LazyBag(
                self.element_type,
                (len(selected),),
                selected,
                self.graph,
                self.element_value_type,
            )

        d0, d1 = dims[0], dims[1]
        rows = self.shape[0]
        if isinstance(d0, DimIndex) and isinstance(d1, DimIndex):
            return self.elements[d1.index * rows + d0.index]
        if isinstance(d0, DimRange) and isinstance(d1, DimIndex):
            col = d1.index
            selected = tuple(
                self.elements[col * rows + r] for r in range(d0.start, d0.stop, d0.step)
            )
            return LazyBag(
                self.element_type,
                (len(selected),),
                selected,
                self.graph,
                self.element_value_type,
            )
        if isinstance(d0, DimIndex) and isinstance(d1, DimRange):
            row = d0.index
            selected = tuple(
                self.elements[c * rows + row] for c in range(d1.start, d1.stop, d1.step)
            )
            return LazyBag(
                self.element_type,
                (len(selected),),
                selected,
                self.graph,
                self.element_value_type,
            )

        assert isinstance(d0, DimRange) and isinstance(d1, DimRange)
        selected = tuple(
            self.elements[c * rows + r]
            for c in range(d1.start, d1.stop, d1.step)
            for r in range(d0.start, d0.stop, d0.step)
        )
        return LazyBag(
            self.element_type,
            (d0.length, d1.length),
            selected,
            self.graph,
            self.element_value_type,
        )

    def transpose(self) -> LazyBag[E]:
        """Symbolically transpose a 2D LazyBag (column-major permutation, zero graph nodes)."""
        if len(self.shape) != 2:
            raise ValueError(f"transpose requires 2D LazyBag, got shape {self.shape}")
        rows, cols = self.shape
        transposed = tuple(
            self.elements[new_r * rows + new_c] for new_c in range(rows) for new_r in range(cols)
        )
        return LazyBag(
            self.element_type, (cols, rows), transposed, self.graph, self.element_value_type
        )

    def reshape(self, new_shape: tuple[int, ...]) -> LazyBag[E]:
        """Symbolically reshape preserving column-major flat element order."""
        return LazyBag(
            self.element_type, new_shape, self.elements, self.graph, self.element_value_type
        )

    def materialize(self) -> tuple[int, TensorSpec]:
        """Emit a TensorGather node in the graph and return ``(node_id, TensorSpec)``."""
        node = TensorGather(
            sources=tuple(elem.ref for elem in self.elements),
            shape=self.shape,
            element_type=self.resolved_element_value_type,
        )
        node_id = self.graph.add_node(node)
        return node_id, TensorSpec(ref=OutputRef(node_id=node_id, port="value"), shape=self.shape)
