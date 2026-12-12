"""Scheduler protocols, FIFO baseline, and FscHeadroomScheduler."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class HeadroomConfig:
    """Tuning parameters for `FscHeadroomScheduler`."""

    cohort_n: int = 16
    frontier_cap: int = 32
    n_headroom: int = 10
    reach: int = 2
    break_burst: int = 4
    break_chunk: int = 4


_DEFAULT_HEADROOM_CONFIG = HeadroomConfig()


class _StickyCohort:
    """Arrival batch splitting ready nodes into inline and opaque FIFO deques."""

    __slots__ = ("inline", "opaque")

    def __init__(self) -> None:
        self.inline: deque[NodeId] = deque()
        self.opaque: deque[NodeId] = deque()


class FscHeadroomScheduler:
    """Mixed LIFO/FIFO headroom scheduler ported from Breadboard's isolated sort.

    Groups ready arrivals into fixed-size cohorts (`_StickyCohort`), favors sticky runs
    of the current `ExecutionClass`, widens inline runs across recent cohorts while
    register pressure and storage frontier stay under headroom caps, flips to opaque
    calls at chunk cuts (`cut_epoch` edge detection), and breaks long opaque bursts
    when retiring inline work is reachable under an elevated frontier.
    """

    __slots__ = (
        "_config",
        "_cohort_n",
        "_frontier_cap",
        "_n_headroom",
        "_reach",
        "_break_burst",
        "_break_chunk",
        "_cohorts",
        "_is_inline_mode",
        "_seen_cut_epoch",
        "_opaque_run",
    )

    def __init__(self, config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG) -> None:
        self._config = config
        self._cohort_n = config.cohort_n
        self._frontier_cap = config.frontier_cap
        self._n_headroom = config.n_headroom
        self._reach = config.reach
        self._break_burst = config.break_burst
        self._break_chunk = config.break_chunk
        self._cohorts: list[_StickyCohort] = []
        self._is_inline_mode: bool = True
        self._seen_cut_epoch: int = 0
        self._opaque_run: int = 0

    @property
    def name(self) -> str:
        return "FscHeadroomScheduler"

    @property
    def config(self) -> HeadroomConfig:
        return self._config

    def _find_burst_break_target(self, view: SortView) -> tuple[int, int] | None:
        """Single-pass scan from newest to oldest reachable cohort with early exit.

        Returns `(cohort_idx, inline_pos)` of the first retiring inline node in the
        newest reachable cohort containing one, iff at least `break_chunk` retiring
        inline nodes exist across `[max(0, newest - reach), newest]`.
        """
        cohorts = self._cohorts
        newest = len(cohorts) - 1
        lower = newest - self._reach
        if lower < 0:
            lower = 0
        break_chunk = self._break_chunk

        # Prefer combined single-lookup helper on SortContext if available, falling
        # back cleanly to the standard SortView protocol for custom views.
        fast_check = getattr(view, "is_retiring_or_consumes_live", None)
        consumes_live = view.consumes_live
        storage_delta = view.storage_delta

        total = 0
        first_target: tuple[int, int] | None = None
        for idx in range(newest, lower - 1, -1):
            inline = cohorts[idx].inline
            if not inline:
                continue
            if fast_check is not None:
                for pos, node in enumerate(inline):
                    if fast_check(node):
                        if first_target is None:
                            first_target = (idx, pos)
                        total += 1
                        if total >= break_chunk:
                            return first_target
            else:
                for pos, node in enumerate(inline):
                    if consumes_live(node) or storage_delta(node)[1] > 0:
                        if first_target is None:
                            first_target = (idx, pos)
                        total += 1
                        if total >= break_chunk:
                            return first_target
        return None

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        cohort_n = self._cohort_n
        cohorts = self._cohorts
        inline_cls = ExecutionClass.INLINE
        exec_class_fn = view.execution_class
        tail = cohorts[-1] if cohorts else None
        tail_len = (len(tail.inline) + len(tail.opaque)) if tail is not None else cohort_n

        for node_id in nodes:
            if tail is None or tail_len >= cohort_n:
                tail = _StickyCohort()
                cohorts.append(tail)
                tail_len = 0
            if exec_class_fn(node_id) is inline_cls:
                tail.inline.append(node_id)
            else:
                tail.opaque.append(node_id)
            tail_len += 1

    def next_node(self, view: SortView) -> NodeId | None:
        cohorts = self._cohorts
        n_cohorts = len(cohorts)
        if n_cohorts == 0:
            return None

        # Chunk cut kills register state, so flip to opaque calls right after a cut.
        epoch = view.cut_epoch()
        if epoch != self._seen_cut_epoch:
            self._seen_cut_epoch = epoch
            self._is_inline_mode = False
            self._opaque_run = 0

        # Burst break: drain reachable retiring inline work during long opaque runs
        # when the storage frontier is elevated.
        if (
            not self._is_inline_mode
            and self._opaque_run >= self._break_burst
            and view.storage_frontier_count() >= self._n_headroom
        ):
            target = self._find_burst_break_target(view)
            if target is not None:
                idx, pos = target
                cohort = cohorts[idx]
                node = cohort.inline[pos]
                del cohort.inline[pos]
                if not cohort.inline and not cohort.opaque:
                    del cohorts[idx]
                self._is_inline_mode = True
                self._opaque_run = 0
                return node

        # Widen the inline run: reach back to an older cohort while under headroom caps.
        if (
            self._is_inline_mode
            and n_cohorts > 1
            and view.storage_frontier_count() < self._frontier_cap
            and view.live_count() < self._n_headroom
        ):
            newest = n_cohorts - 1
            lower = newest - self._reach
            if lower < 0:
                lower = 0
            for idx in range(lower, newest):
                cohort = cohorts[idx]
                if cohort.inline:
                    node = cohort.inline.popleft()
                    if not cohort.inline and not cohort.opaque:
                        del cohorts[idx]
                    self._opaque_run = 0
                    return node

        # Default sticky pop from the newest cohort.
        tail = cohorts[-1]
        if self._is_inline_mode:
            if tail.inline:
                node = tail.inline.popleft()
                self._opaque_run = 0
            else:
                node = tail.opaque.popleft()
                self._is_inline_mode = False
                self._opaque_run = 1
        elif tail.opaque:
            node = tail.opaque.popleft()
            self._opaque_run += 1
        else:
            node = tail.inline.popleft()
            self._is_inline_mode = True
            self._opaque_run = 0

        if not tail.inline and not tail.opaque:
            cohorts.pop()
        return node
