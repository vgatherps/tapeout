"""Scheduler protocols and baseline FIFO scheduler for topological sort."""

from __future__ import annotations

from collections import deque
from typing import Protocol, runtime_checkable

from tapeout.sort.types import ExecutionClass, NodeId


@runtime_checkable
class SortView(Protocol):
    """Read-only view of sort state exposed to schedulers."""

    def live_count(self) -> int:
        """Return the number of edges currently hot in registers."""
        ...

    def storage_frontier_count(self) -> int:
        """Return the number of produced edges with unscheduled consumers."""
        ...

    def consumes_live(self, node: NodeId) -> bool:
        """Return whether `node` consumes at least one currently register-live edge."""
        ...

    def storage_delta(self, node: NodeId) -> tuple[int, int]:
        """Return `(created, retired)` storage-frontier edge counts if `node` runs next."""
        ...

    def cut_epoch(self) -> int:
        """Return the chunk-boundary epoch (cuts + legitimate frame exits seen so far)."""
        ...

    def execution_class(self, node: NodeId) -> ExecutionClass:
        """Return the `ExecutionClass` of `node`."""
        ...


@runtime_checkable
class Scheduler(Protocol):
    """Priority-queue protocol for selecting among topologically ready nodes in a frame.

    Contract enforced by the sort engine:
    - `next_node` may only return a `NodeId` previously offered via `add_ready` in the
      current frame and not yet returned.
    - `next_node` may return `None` only when it holds no unreturned nodes.
    """

    @property
    def name(self) -> str:
        """Human-readable scheduler name for contract diagnostics."""
        ...

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        """Accept newly ready nodes eligible to execute in the current frame."""
        ...

    def next_node(self, view: SortView) -> NodeId | None:
        """Pop and return the next node to schedule, or `None` if holding none."""
        ...


class FifoScheduler:
    """Deterministic FIFO baseline scheduler."""

    __slots__ = ("_queue",)

    def __init__(self) -> None:
        self._queue: deque[NodeId] = deque()

    @property
    def name(self) -> str:
        return "FifoScheduler"

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        del view
        self._queue.extend(nodes)

    def next_node(self, view: SortView) -> NodeId | None:
        del view
        if not self._queue:
            return None
        return self._queue.popleft()
