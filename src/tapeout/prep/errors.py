"""Exception hierarchy for graph preparation (registry, snapshot, validation, DCE)."""

from __future__ import annotations


class GraphPrepError(ValueError):
    """Base error raised during graph preparation."""


class RegistryError(GraphPrepError):
    """Raised when a node_registry.json v2 payload is malformed or inconsistent."""


class GraphValidationError(GraphPrepError):
    """Raised when a graph fails pre-DCE structural, typing, or wiring validation."""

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
