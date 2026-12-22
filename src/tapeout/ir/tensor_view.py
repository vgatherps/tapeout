"""Trace tensor views to column-major storage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np
from numpy.typing import NDArray

from tapeout.ir.nodes import (
    DimIndex,
    DimSpec,
    GraphNode,
    TensorIndex,
    TensorReshape,
    TensorSlice,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, OutputRef

type _Transform = TensorSlice | TensorTranspose | TensorReshape


def column_major_index(indices: tuple[int, ...], shape: tuple[int, ...]) -> int:
    return indices[0] if len(indices) == 1 else indices[0] + indices[1] * shape[0]


@lru_cache(maxsize=1)
def _storage_indices(size: int) -> NDArray[np.intp]:
    storage = np.arange(size, dtype=np.intp)
    storage.flags.writeable = False
    return storage


def _slice(indices: NDArray[np.intp], dims: tuple[DimSpec, ...]) -> NDArray[np.intp]:
    return indices[tuple(
        d.index if isinstance(d, DimIndex) else slice(d.start, d.stop, d.step)
        for d in dims
    )]


def _indices(
    shape: tuple[int, ...], transforms: tuple[_Transform, ...], dims: tuple[DimSpec, ...] = ()
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    storage = _storage_indices(prod(shape))
    indices = storage.reshape(shape, order="F")
    for view in reversed(transforms):
        if isinstance(view, TensorReshape):
            indices = indices.reshape(view.shape, order="F")
        elif isinstance(view, TensorTranspose):
            indices = indices.T
        else:
            indices = _slice(indices, view.dims)
    if dims:
        indices = _slice(indices, dims)
    return storage, indices.ravel(order="F")


def _offset(storage: NDArray[np.intp], flat: NDArray[np.intp]) -> int | None:
    start = int(flat[0])
    return start if np.array_equal(flat, storage[start:start + flat.size]) else None


@dataclass(frozen=True, slots=True)
class TensorView:
    source: Endpoint
    transforms: tuple[_Transform, ...]
    has_slice: bool

    def source_index(self, index: TensorIndex) -> int:
        """Map a flat index back to storage. Reshaping preserves column-major offsets."""
        flat = column_major_index(index.indices, index.source.shape)
        for view in self.transforms:
            if isinstance(view, TensorReshape):
                continue
            rows = view.output_shape[0]
            if isinstance(view, TensorTranspose):
                flat = flat // rows + (flat % rows) * view.source.shape[0]
            else:
                selected = iter(
                    (flat,) if len(view.output_shape) == 1 else (flat % rows, flat // rows)
                )
                indices = tuple(
                    d.index if isinstance(d, DimIndex) else d.start + d.step * next(selected)
                    for d in view.dims
                )
                flat = column_major_index(indices, view.source.shape)
        return flat

    def source_indices(self) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Return the root and the selected storage indices in column-major order."""
        return _indices(self.transforms[-1].source.shape, self.transforms)

    def contiguous_offset(self) -> int | None:
        """Return the first storage index if the view occupies consecutive elements."""
        if not self.transforms:
            return 0
        return _offset(*self.source_indices())


def tensor_view(nodes: Mapping[int, GraphNode], ep: Endpoint) -> TensorView:
    """Collect the transforms shared by every index into this tensor."""
    transforms: list[_Transform] = []
    has_slice = False
    while isinstance(ep, OutputRef):
        node = nodes[ep.node_id]
        if not isinstance(node, (TensorSlice, TensorReshape, TensorTranspose)):
            break
        has_slice = has_slice or isinstance(node, TensorSlice)
        transforms.append(node)
        ep = node.source.ref
    return TensorView(ep, tuple(transforms), has_slice)


def slice_offset(
    nodes: Mapping[int, GraphNode],
    spec: TensorSpec | None,
    shape: tuple[int, ...],
    dims: tuple[DimSpec, ...],
) -> int | None:
    """Check a proposed slice without adding a node or materializing a symbolic gather."""
    transforms = tensor_view(nodes, spec.ref).transforms if spec is not None else ()
    root = transforms[-1].source.shape if transforms else shape
    return _offset(*_indices(root, transforms, dims))
