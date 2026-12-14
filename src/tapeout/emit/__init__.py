"""C++ board generation for resolved execution plans."""

from tapeout.emit.abi import emit_catalog
from tapeout.emit.bindings import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    StructuralConstant,
    ViewRef,
)
from tapeout.emit.board import emit_board

__all__ = [
    "BoardSpec",
    "Buffer",
    "BufferRef",
    "Copy",
    "Entry",
    "Instance",
    "Method",
    "Ref",
    "StructuralConstant",
    "ViewRef",
    "emit_board",
    "emit_catalog",
]
