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
    GraphNode,
    TensorIndex,
    TensorReshape,
    TensorSlice,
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

    def source_indices(self) -> NDArray[np.intp]:
        """Return the selected storage indices in column-major order."""
        shape = self.transforms[-1].source.shape
        indices = _storage_indices(prod(shape)).reshape(shape, order="F")
        for view in reversed(self.transforms):
            if isinstance(view, TensorReshape):
                indices = indices.reshape(view.shape, order="F")
            elif isinstance(view, TensorTranspose):
                indices = indices.T
            else:
                indices = indices[tuple(
                    d.index if isinstance(d, DimIndex) else slice(d.start, d.stop, d.step)
                    for d in view.dims
                )]
        return indices.ravel(order="F")

    def contiguous_offset(self) -> int | None:
        """Return the first storage index if the view occupies consecutive elements."""
        if not self.transforms:
            return 0
        flat = self.source_indices()
        start = int(flat[0])
        storage = _storage_indices(prod(self.transforms[-1].source.shape))
        return start if np.array_equal(flat, storage[start:start + flat.size]) else None

    def strides(self, shape: tuple[int, ...]) -> tuple[int, tuple[int, ...]] | None:
        """A reshape can break the constant step along an axis."""
        indices = self.source_indices().reshape(shape, order="F")
        steps = []
        for axis, size in enumerate(shape):
            if size == 1:
                steps.append(0)
                continue
            differences = np.diff(indices, axis=axis)
            step = int(differences.flat[0])
            if step < 0 or not np.all(differences == step):
                return None
            steps.append(step)
        return int(indices.flat[0]), tuple(steps)


def tensor_view(nodes: Mapping[int, GraphNode], ep: Endpoint | TensorSlice) -> TensorView:
    """Trace an existing tensor or a proposed slice back to its storage."""
    transforms: list[_Transform] = []
    if isinstance(ep, TensorSlice):
        transforms.append(ep)
        ep = ep.source.ref
    has_slice = bool(transforms)
    while isinstance(ep, OutputRef):
        node = nodes[ep.node_id]
        if not isinstance(node, (TensorSlice, TensorReshape, TensorTranspose)):
            break
        has_slice = has_slice or isinstance(node, TensorSlice)
        transforms.append(node)
        ep = node.source.ref
    return TensorView(ep, tuple(transforms), has_slice)
