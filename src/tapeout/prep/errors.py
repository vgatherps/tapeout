"""Exception hierarchy for graph preparation."""

from __future__ import annotations

from tapeout.registry import RegistryError


class GraphPrepError(ValueError):
    """Base error raised during graph preparation."""


class GraphLoadError(GraphPrepError):
    """Raised when a live Graph or graph.json v2 payload cannot be snapshotted or decoded."""


class GraphValidationError(GraphPrepError):
    """Raised when a graph fails pre-DCE structural, typing, parameter, or wiring validation."""

    def __init__(
        self,
        message: str,
        *,
        node_id: int | None = None,
        port: str | None = None,
    ) -> None:
        self.node_id = node_id
        self.port = port
        prefix_parts: list[str] = []
        if node_id is not None:
            prefix_parts.append(f"node {node_id}")
        if port is not None:
            prefix_parts.append(f"port {port!r}")
        full_message = f"{', '.join(prefix_parts)}: {message}" if prefix_parts else message
        super().__init__(full_message)


__all__ = [
    "GraphLoadError",
    "GraphPrepError",
    "GraphValidationError",
    "RegistryError",
]
