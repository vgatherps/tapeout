"""Scheduler protocols, FIFO baseline, and O(V + E) Dial-bucket `WavefrontScheduler`."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from tapeout.sort.types import ExecutionClass, NodeId

_MIN_BUCKET = -4
_MAX_BUCKET = 4
_ZERO_BUCKET = -_MIN_BUCKET
_NUM_BUCKETS = _MAX_BUCKET - _MIN_BUCKET + 1


def _bucket_index(delta: int) -> int:
    """Clamp a register or frontier delta into `0.._NUM_BUCKETS-1`."""
    if delta <= _MIN_BUCKET:
        return 0
    if delta >= _MAX_BUCKET:
        return _NUM_BUCKETS - 1
    return delta - _MIN_BUCKET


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

    def weight_since_last_cut(self) -> int:
        """Return accumulated node weight since the previous cut or frame entry."""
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

    def storage_frontier_delta(self, node: NodeId) -> int:
        """Predict the net `created - retired` storage-frontier delta if `node` runs next."""
        ...

    def consumes_live(self, node: NodeId) -> bool:
        """Return whether `node` consumes at least one currently register-live edge."""
        ...

    def is_retiring_or_consumes_live(self, node: NodeId) -> bool:
        """Return whether `node` consumes any live edge or retires a storage-frontier edge."""
        ...

    def drain_dirty_nodes(self) -> tuple[NodeId, ...]:
        """Return and clear nodes whose retiring live/frontier counts recently changed."""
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
class WavefrontConfig:
    """Tuning parameters for `WavefrontScheduler`."""

    w_low: int = 6
    w_high: int = 10
    drain_weight: int = 20
    opaque_drain_weight: int = 10
    frontier_cap: int = 32


_DEFAULT_WAVEFRONT_CONFIG = WavefrontConfig()


class WavefrontScheduler:
    """O(V + E) Dial-bucket wavefront scheduler balancing ILP interleaving and register pressure.

    Ready nodes sit in 9 FIFO ordered-set buckets (`dict[NodeId, None]`) indexed by
    clamped delta `[-4, +4]`:
    - `inline` buckets use register-live delta (`compute_delta`).
    - `opaque` buckets use storage-frontier delta (`storage_frontier_delta`).

    Because `dict` preserves insertion order and supports O(1) head pop and arbitrary
    delete, FIFO pops inside bucket `0` automatically interleave up to `w_low..w_high`
    independent signal chains in lockstep round-robin, while `drain_dirty_nodes()` keeps
    buckets exact in O(1) per `remaining: 2 -> 1` transition.
    """

    def __init__(self, config: WavefrontConfig = _DEFAULT_WAVEFRONT_CONFIG) -> None:
        self._config = config
        self._inline: tuple[dict[NodeId, None], ...] = tuple({} for _ in range(_NUM_BUCKETS))
        self._inline_bucket: dict[NodeId, int] = {}
        self._frontier_retiring_inline: dict[NodeId, None] = {}
        self._opaque: tuple[dict[NodeId, None], ...] = tuple({} for _ in range(_NUM_BUCKETS))
        self._opaque_bucket: dict[NodeId, int] = {}
        self._bound_to_sort: bool = False

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def config(self) -> WavefrontConfig:
        return self._config

    # ===== Bucket maintenance =====

    def _update_frontier_retiring(self, nid: NodeId, view: SortView) -> None:
        if view.storage_frontier_delta(nid) < 0:
            self._frontier_retiring_inline[nid] = None
        else:
            self._frontier_retiring_inline.pop(nid, None)

    def _sync_dirty(self, view: SortView) -> None:
        """Reposition ready nodes whose retiring live/frontier counts changed."""
        inline_bucket = self._inline_bucket
        opaque_bucket = self._opaque_bucket
        for nid in view.drain_dirty_nodes():
            old = inline_bucket.get(nid)
            if old is not None:
                new = _bucket_index(view.compute_delta(nid))
                if new != old:
                    del self._inline[old][nid]
                    self._inline[new][nid] = None
                    inline_bucket[nid] = new
                self._update_frontier_retiring(nid, view)
                continue
            old = opaque_bucket.get(nid)
            if old is not None:
                new = _bucket_index(view.storage_frontier_delta(nid))
                if new != old:
                    del self._opaque[old][nid]
                    self._opaque[new][nid] = None
                    opaque_bucket[nid] = new

    def _pop_inline_node(self, nid: NodeId) -> NodeId:
        bucket_idx = self._inline_bucket.pop(nid)
        del self._inline[bucket_idx][nid]
        self._frontier_retiring_inline.pop(nid, None)
        return nid

    @staticmethod
    def _pop_from_range(
        buckets: tuple[dict[NodeId, None], ...],
        index_map: dict[NodeId, int],
        start: int,
        stop: int,
    ) -> NodeId | None:
        for idx in range(start, stop):
            bucket = buckets[idx]
            if bucket:
                nid = next(iter(bucket))
                del bucket[nid]
                del index_map[nid]
                return nid
        return None

    @staticmethod
    def _has_retiring(buckets: tuple[dict[NodeId, None], ...]) -> bool:
        return any(buckets[idx] for idx in range(_ZERO_BUCKET))

    # ===== Scheduler interface =====

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        self._sync_dirty(view)
        exec_class = view.execution_class
        for nid in nodes:
            if exec_class(nid) is ExecutionClass.INLINE:
                b = _bucket_index(view.compute_delta(nid))
                self._inline[b][nid] = None
                self._inline_bucket[nid] = b
                self._update_frontier_retiring(nid, view)
            else:
                b = _bucket_index(view.storage_frontier_delta(nid))
                self._opaque[b][nid] = None
                self._opaque_bucket[nid] = b

    def _should_drain_frontier_inline(self, view: SortView) -> bool:
        """At live == 0 with high storage frontier, let frontier-retiring inline break in."""
        return (
            view.storage_frontier_count() >= self._config.frontier_cap
            and not self._has_retiring(self._opaque)
            and bool(self._frontier_retiring_inline)
        )

    def _pick_opaque(self, view: SortView) -> bool:
        """Decide whether to pop an opaque node before inline work."""
        if not self._opaque_bucket:
            return False
        if not self._inline_bucket:
            return True
        if view.live_count() > 0:
            # Never clobber an active inline register wavefront while inline work remains.
            return False
        return not self._should_drain_frontier_inline(view)

    def next_node(self, view: SortView) -> NodeId | None:
        self._sync_dirty(view)
        if not self._inline_bucket and not self._opaque_bucket:
            return None

        if self._pick_opaque(view):
            return self._pop_from_range(self._opaque, self._opaque_bucket, 0, _NUM_BUCKETS)

        if view.live_count() == 0 and self._opaque_bucket and self._should_drain_frontier_inline(
            view
        ):
            return self._pop_inline_node(next(iter(self._frontier_retiring_inline)))

        # Inline: retire first; expand up to w_low when not draining; else cruise/fallback.
        cfg = self._config
        live = view.live_count()
        w_acc = view.weight_since_last_cut()
        draining = (
            live >= cfg.w_high
            or w_acc >= cfg.drain_weight
            or (bool(self._opaque_bucket) and w_acc >= cfg.opaque_drain_weight)
            or len(self._inline_bucket) <= live
        )

        # 1. Strictly retiring inline nodes (delta < 0) always reduce register pressure.
        retiring = self._pop_from_range(self._inline, self._inline_bucket, 0, _ZERO_BUCKET)
        if retiring is not None:
            self._frontier_retiring_inline.pop(retiring, None)
            return retiring

        # 2. Below w_low and not draining: open another parallel chain (delta > 0) for ILP.
        if not draining and live < cfg.w_low:
            expanding = self._pop_from_range(
                self._inline, self._inline_bucket, _ZERO_BUCKET + 1, _NUM_BUCKETS
            )
            if expanding is not None:
                self._frontier_retiring_inline.pop(expanding, None)
                return expanding

        # 3. Cruise (delta == 0 FIFO round-robin) or fallback to delta > 0 if nothing <= 0 is ready.
        picked = self._pop_from_range(self._inline, self._inline_bucket, _ZERO_BUCKET, _NUM_BUCKETS)
        if picked is not None:
            self._frontier_retiring_inline.pop(picked, None)
        return picked


@dataclass(frozen=True)
class WavefrontPolicy:
    """Stateless reusable `SchedulerFactory` creating fresh `WavefrontScheduler`s."""

    config: WavefrontConfig = _DEFAULT_WAVEFRONT_CONFIG

    def __call__(self) -> WavefrontScheduler:
        return WavefrontScheduler(self.config)
