"""Scheduler protocols, FIFO baseline, `FscHeadroomScheduler`, and `FscHeadroomPolicy`."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from tapeout.sort.types import ExecutionClass, NodeId


@runtime_checkable
class SortView(Protocol):
    """Read-only view of sort and live-variable pressure state exposed to schedulers."""

    def execution_class(self, node: NodeId) -> ExecutionClass:
        """Return the `ExecutionClass` of `node`."""
        ...

    def weight(self, node: NodeId) -> int:
        """Return the continuation-cut weight of `node`."""
        ...

    def materializes(self, node: NodeId) -> bool:
        """Return whether `node` emits real work that keeps its frame legitimate."""
        ...

    def cut_epoch(self) -> int:
        """Return the chunk-boundary epoch (cuts + legitimate frame exits seen so far)."""
        ...

    def live_count(self) -> int:
        """Return the number of edges currently hot in registers."""
        ...

    def storage_frontier_count(self) -> int:
        """Return the number of produced edges with unscheduled consumers."""
        ...

    def compute_delta(self, node: NodeId) -> int:
        """Predict the change in register-live count if `node` runs next."""
        ...

    def consumes_live(self, node: NodeId) -> bool:
        """Return whether `node` consumes at least one currently register-live edge."""
        ...

    def is_retiring_or_consumes_live(self, node: NodeId) -> bool:
        """Return whether `node` consumes any live edge or retires a storage-frontier edge."""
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


SchedulerFactory = Callable[[], Scheduler]


class FifoScheduler:
    """Deterministic FIFO baseline scheduler."""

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
    """Single-use Frontier / Stack-Cut (FSC) headroom `Scheduler`.

    "FSC" denotes the two pressure signals driving scheduling decisions: the storage
    **F**rontier count and **S**tack-**C**ut (`CutContinuation` / frame-exit) epochs.

    Groups ready arrivals into fixed-size sticky cohorts (`_StickyCohort`), favors
    sticky runs of the current `ExecutionClass`, widens inline runs across recent
    cohorts while register pressure and storage frontier stay under headroom caps,
    flips to opaque calls at chunk cuts (`cut_epoch` edge detection), and breaks long
    opaque bursts when retiring inline work is reachable under an elevated frontier.

    Instances hold per-sort mutable cohort/mode state and are single-use across sorts;
    use `FscHeadroomPolicy` (or any zero-argument `SchedulerFactory`) to run repeated
    sorts with fresh isolated state. Subclassing `FscHeadroomScheduler` and overriding
    `add_ready` or `next_node` works directly.
    """

    def __init__(self, config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG) -> None:
        self._config = config
        self._cohorts: list[_StickyCohort] = []
        self._is_inline_mode: bool = True
        self._seen_cut_epoch: int = 0
        self._opaque_run: int = 0
        self._bound_to_sort: bool = False

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def config(self) -> HeadroomConfig:
        return self._config

    def _find_burst_break_target(self, view: SortView) -> tuple[int, int] | None:
        """Single-pass scan from newest to oldest reachable cohort with early exit.

        Returns `(cohort_idx, inline_pos)` of the first retiring/live-consuming inline
        node in the newest reachable cohort containing one, iff at least `break_chunk`
        such inline nodes exist across `[max(0, newest - reach), newest]`.
        """
        cohorts = self._cohorts
        newest = len(cohorts) - 1
        lower = max(0, newest - self._config.reach)
        break_chunk = self._config.break_chunk
        check = view.is_retiring_or_consumes_live

        total = 0
        first_target: tuple[int, int] | None = None
        for idx in range(newest, lower - 1, -1):
            inline = cohorts[idx].inline
            if not inline:
                continue
            for pos, node in enumerate(inline):
                if check(node):
                    if first_target is None:
                        first_target = (idx, pos)
                    total += 1
                    if total >= break_chunk:
                        return first_target
        return None

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        cohort_n = self._config.cohort_n
        cohorts = self._cohorts
        exec_class_fn = view.execution_class
        tail = cohorts[-1] if cohorts else None
        tail_len = (len(tail.inline) + len(tail.opaque)) if tail is not None else cohort_n

        for node_id in nodes:
            if tail is None or tail_len >= cohort_n:
                tail = _StickyCohort()
                cohorts.append(tail)
                tail_len = 0
            if exec_class_fn(node_id) is ExecutionClass.INLINE:
                tail.inline.append(node_id)
            else:
                tail.opaque.append(node_id)
            tail_len += 1

    def next_node(self, view: SortView) -> NodeId | None:
        cohorts = self._cohorts
        n_cohorts = len(cohorts)
        if n_cohorts == 0:
            return None

        cfg = self._config

        # Chunk cut kills register state, so flip to opaque calls right after a cut.
        epoch = view.cut_epoch()
        if epoch != self._seen_cut_epoch:
            self._seen_cut_epoch = epoch
            self._is_inline_mode = False
            self._opaque_run = 0

        # Burst break: drain reachable retiring/live-consuming inline work during long
        # opaque runs when the storage frontier is elevated.
        if (
            not self._is_inline_mode
            and self._opaque_run >= cfg.break_burst
            and view.storage_frontier_count() >= cfg.n_headroom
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
            and view.storage_frontier_count() < cfg.frontier_cap
            and view.live_count() < cfg.n_headroom
        ):
            newest = n_cohorts - 1
            lower = max(0, newest - cfg.reach)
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


@dataclass(frozen=True)
class FscHeadroomPolicy:
    """Stateless reusable `SchedulerFactory` creating fresh `FscHeadroomScheduler`s."""

    config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG

    def __call__(self) -> FscHeadroomScheduler:
        return FscHeadroomScheduler(self.config)
