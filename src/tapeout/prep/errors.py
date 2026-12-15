"""Exception hierarchy for graph preparation."""

from __future__ import annotations

from tapeout.registry import RegistryError


class GraphPrepError(ValueError):
    """Base error raised during graph preparation."""


class GraphLoadError(GraphPrepError):
    """Raised when a live Graph or graph.json v2 payload cannot be snapshotted or decoded."""


__all__ = [
    "GraphLoadError",
    "GraphPrepError",
    "RegistryError",
]
