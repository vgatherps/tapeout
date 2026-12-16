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
)
from tapeout.emit.board import emit_board
from tapeout.ir.nodes import StructuralConstant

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
    "emit_board",
    "emit_catalog",
]
