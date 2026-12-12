"""Event-aware topological sort engine with dense internal indexing."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass

from tapeout.sort.live_tracker import LiveVariableTracker
from tapeout.sort.scheduler import (
    FscHeadroomScheduler,
    HeadroomConfig,
    Scheduler,
)
from tapeout.sort.types import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionItem,
    ExecutionPlan,
    NodeId,
    NodeItem,
)
from tapeout.sort.validation import validate_plan


class SortError(ValueError):
    """Raised when graph pre-validation, scheduling, or scheduler contracts fail."""


@dataclass(frozen=True)
class CutConfig:
    """Weight thresholds controlling continuation-cut insertion.

    Thresholds count accumulated node weights since the previous cut or legitimate
    frame exit. Weight-0 nodes never trigger a cut and add 0 to the accumulator.
    """

    transition_threshold: int = 10
    accumulation_threshold: int = 20
    force_threshold: int = 50


_DEFAULT_CUT_CONFIG = CutConfig()


def validate_graph(graph: ExecutionGraph) -> None:
    """Validate structural graph invariants before sorting.

    Enforces all six pre-sort checks from Breadboard's isolated sort:
    1. Every node dependency references an existing node in `graph.nodes`, and every
       node in `graph.nodes` has an entry in `graph.node_types`.
    2. Every `EventHandler`'s event exists in `graph.events` or `graph.external_events`.
    3. Every triggered event on any node exists in `graph.events` or `graph.external_events`.
    4. Every registered internal event's producer exists in `graph.nodes`.
    5. Every registered internal event's producer actually triggers that event.
    6. No event is registered both as external and as produced by a node.
    """
    # 1. All node dependencies reference valid nodes, and all nodes have node_types.
    for node_id, deps in graph.nodes.items():
        if node_id not in graph.node_types:
            raise SortError(f"Node {node_id} is missing from node_types")
        for dep in deps:
            if dep not in graph.nodes:
                raise SortError(f"Node {node_id} depends on non-existent node {dep}")

    for node_id in graph.node_types:
        if node_id not in graph.nodes:
            raise SortError(f"Node {node_id} in node_types is missing from nodes")

    # 2. Event handlers require their event to exist.
    all_events: set[EventId] = set(graph.events.keys()) | graph.external_events
    for node_id, node_type in graph.node_types.items():
        if isinstance(node_type, EventHandler) and node_type.event not in all_events:
            raise SortError(
                f"Node {node_id} requires non-existent event {node_type.event}"
            )

    # 3. All triggered events exist in graph; record producer->event matches for check 5.
    matched_events: set[EventId] = set()
    for node_id, node_type in graph.node_types.items():
        for event_id in node_type.triggered_events:
            if event_id not in all_events:
                raise SortError(f"Node {node_id} triggers unknown event {event_id}")
            if graph.events.get(event_id) == node_id:
                matched_events.add(event_id)

    # 4. Event producers exist.
    for event_id, producer_node in graph.events.items():
        if producer_node not in graph.nodes:
            raise SortError(
                f"Event {event_id} produced by non-existent node {producer_node}"
            )

    # 5. Event producers actually trigger their events.
    for event_id, producer_node in graph.events.items():
        if event_id not in matched_events:
            raise SortError(
                f"Event {event_id} has producer {producer_node} "
                "but that node does not trigger it"
            )

    # 6. No event is both external and produced by a call.
    for event_id, producer_node in graph.events.items():
        if event_id in graph.external_events:
            raise SortError(
                f"Event {event_id} is registered both as external and as "
                f"produced by {producer_node}"
            )

    # 7. ExecutionHints weights must be non-negative integers (not bool).
    for node_id, hints in graph.execution_hints.items():
        if isinstance(hints.weight, bool) or hints.weight < 0:
            raise SortError(
                f"Node {node_id} has invalid weight {hints.weight!r} "
                "(must be a non-negative int)"
            )


class _ActiveFrame:
    """Mutable stack entry for iterative frame scheduling."""

    __slots__ = (
        "frame_idx",
        "event_idx",
        "saved_weight",
        "items",
        "ready_free",
        "offered",
        "outstanding",
        "has_materializing",
    )

    def __init__(self, frame_idx: int, event_idx: int, saved_weight: int = 0) -> None:
        self.frame_idx = frame_idx
        self.event_idx = event_idx
        self.saved_weight = saved_weight
        self.items: list[ExecutionItem] = []
        self.ready_free: deque[int] = deque()
        self.offered: set[int] = set()
        self.outstanding: int = 0
        self.has_materializing: bool = False


_CUT = CutContinuation()


class SortContext:
    """Dense-indexed mutable execution state for event-aware topological sort.

    Implements the `SortView` protocol so schedulers can inspect execution classes,
    live state, storage frontier, and cut epochs without mutating engine state.
    """

    __slots__ = (
        "_cut_config",
        "_idx_to_node",
        "_node_to_idx",
        "_idx_to_event",
        "_event_to_idx",
        "_unique_deps",
        "_in_degree",
        "_reverse_deps",
        "_scheduled",
        "_scheduled_count",
        "_call_frame",
        "_call_anchor",
        "_weights",
        "_materializes",
        "_exec_classes",
        "_handler_event",
        "_triggered_by_node",
        "_external_flag",
        "_producer_idx",
        "_triggered",
        "_event_parent",
        "_event_depth",
        "_frame_parent",
        "_frame_event",
        "_frame_depth",
        "_frame_is_open",
        "_frame_path_id",
        "_open_frame_ready",
        "_path_trie",
        "_path_depth",
        "_path_sample_frame",
        "_path_registered",
        "_registered_paths_by_ev",
        "_closed_events_by_path",
        "_compat_waiters",
        "_compat_heap",
        "_scan_cursor",
        "_eligibility_checks",
        "_open_event_flags",
        "_open_depth",
        "_ready_handlers_by_event",
        "_event_in_active_index",
        "_ready_external_heap",
        "_root_ready_internal_heap",
        "_held_plain_calls",
        "_held_plain_events_heap",
        "_in_held_plain_heap",
        "_weight_since_last_cut",
        "_prev_live_count",
        "_live_tracker",
    )

    def __init__(
        self,
        graph: ExecutionGraph,
        *,
        cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    ) -> None:
        self._cut_config = cut_config

        # Dense node indexing (0..N-1 in ascending NodeId order).
        idx_to_node: list[NodeId] = sorted(graph.nodes.keys())
        node_to_idx: dict[NodeId, int] = {
            nid: idx for idx, nid in enumerate(idx_to_node)
        }
        self._idx_to_node = idx_to_node
        self._node_to_idx = node_to_idx
        num_nodes = len(idx_to_node)

        # Dense event indexing (0..E-1 in ascending EventId order).
        all_events = sorted(set(graph.events.keys()) | graph.external_events)
        event_to_idx: dict[EventId, int] = {
            ev: idx for idx, ev in enumerate(all_events)
        }
        self._idx_to_event = all_events
        self._event_to_idx = event_to_idx
        num_events = len(all_events)

        # Per-node dense arrays.
        unique_deps: list[tuple[int, ...]] = [()] * num_nodes
        in_degree: list[int] = [0] * num_nodes
        reverse_deps: list[list[int]] = [[] for _ in range(num_nodes)]
        weights: list[int] = [1] * num_nodes
        materializes: list[bool] = [True] * num_nodes
        exec_classes: list[ExecutionClass] = [ExecutionClass.OPAQUE_CALL] * num_nodes
        handler_event: list[int] = [-1] * num_nodes
        triggered_by_node: list[tuple[int, ...]] = [()] * num_nodes

        graph_nodes = graph.nodes
        graph_hints = graph.execution_hints
        graph_node_types = graph.node_types
        has_hints = bool(graph_hints)

        for idx, nid in enumerate(idx_to_node):
            # Deduplicate dependencies on the same edge while keeping deterministic order.
            raw_deps = graph_nodes[nid]
            n_deps = len(raw_deps)
            if n_deps == 1:
                d0 = node_to_idx[raw_deps[0]]
                unique_deps[idx] = (d0,)
                in_degree[idx] = 1
                reverse_deps[d0].append(idx)
            elif n_deps == 2:
                d0 = node_to_idx[raw_deps[0]]
                d1 = node_to_idx[raw_deps[1]]
                if d0 == d1:
                    unique_deps[idx] = (d0,)
                    in_degree[idx] = 1
                    reverse_deps[d0].append(idx)
                elif d0 < d1:
                    unique_deps[idx] = (d0, d1)
                    in_degree[idx] = 2
                    reverse_deps[d0].append(idx)
                    reverse_deps[d1].append(idx)
                else:
                    unique_deps[idx] = (d1, d0)
                    in_degree[idx] = 2
                    reverse_deps[d1].append(idx)
                    reverse_deps[d0].append(idx)
            elif n_deps > 2:
                dedup = sorted({node_to_idx[dep] for dep in raw_deps})
                unique_deps[idx] = tuple(dedup)
                in_degree[idx] = len(dedup)
                for dep_idx in dedup:
                    reverse_deps[dep_idx].append(idx)

            if has_hints:
                hints = graph_hints.get(nid)
                if hints is not None:
                    weights[idx] = hints.weight
                    materializes[idx] = hints.materializes
                    exec_classes[idx] = hints.execution_class

            node_type = graph_node_types[nid]
            if isinstance(node_type, EventHandler):
                handler_event[idx] = event_to_idx[node_type.event]
            if node_type.triggered_events:
                triggered_by_node[idx] = tuple(
                    event_to_idx[ev] for ev in node_type.triggered_events
                )

        self._unique_deps = unique_deps
        self._in_degree = in_degree
        self._reverse_deps = reverse_deps
        self._scheduled: list[bool] = [False] * num_nodes
        self._scheduled_count: int = 0
        self._call_frame: list[int] = [-1] * num_nodes
        self._call_anchor: list[int] = [-1] * num_nodes
        self._weights = weights
        self._materializes = materializes
        self._exec_classes = exec_classes
        self._handler_event = handler_event
        self._triggered_by_node = triggered_by_node

        # Per-event dense arrays.
        external_flag: list[bool] = [False] * num_events
        producer_idx: list[int] = [-1] * num_events
        triggered: list[bool] = [False] * num_events
        event_parent: list[int] = [-1] * num_events
        event_depth: list[int] = [0] * num_events

        for ev in graph.external_events:
            e_idx = event_to_idx[ev]
            external_flag[e_idx] = True
            triggered[e_idx] = True
            event_parent[e_idx] = -1
            event_depth[e_idx] = 1

        for ev, prod_nid in graph.events.items():
            e_idx = event_to_idx[ev]
            producer_idx[e_idx] = node_to_idx[prod_nid]

        self._external_flag = external_flag
        self._producer_idx = producer_idx
        self._triggered = triggered
        self._event_parent = event_parent
        self._event_depth = event_depth

        # Parent-linked FrameInstances (index 0 is root, path_id 0 is root).
        self._frame_parent: list[int] = [-1]
        self._frame_event: list[int] = [-1]
        self._frame_depth: list[int] = [0]
        self._frame_is_open: list[bool] = [True]
        self._frame_path_id: list[int] = [0]
        self._open_frame_ready: list[list[int]] = [[]]

        # Canonical path trie + per-path compatibility cursors (eliminates O(M^2) rescans).
        self._path_trie: dict[tuple[int, int], int] = {}
        self._path_depth: list[int] = [0]
        self._path_sample_frame: list[int] = [0]
        self._path_registered: list[bool] = [False]
        self._registered_paths_by_ev: list[list[int]] = [[] for _ in range(num_events)]
        self._closed_events_by_path: list[set[int]] = [set()]
        self._compat_waiters: list[list[int]] = [[]]
        self._compat_heap: list[list[int]] = [[]]
        self._scan_cursor: list[int] = [0]
        self._eligibility_checks: int = 0

        # Open event flags for O(1) membership and O(depth) subsumption checks.
        self._open_event_flags: list[bool] = [False] * num_events
        self._open_depth: int = 0

        # Ready handlers indexed by event, plus enterable-event heaps.
        ready_handlers_by_event: list[list[int]] = [[] for _ in range(num_events)]
        event_in_active_index: list[bool] = [False] * num_events
        ready_external_heap: list[int] = []
        self._ready_handlers_by_event = ready_handlers_by_event
        self._event_in_active_index = event_in_active_index
        self._ready_external_heap = ready_external_heap
        self._root_ready_internal_heap: list[int] = []

        # Held plain calls keyed by place event_idx (-1 for root, 0..E-1 for event).
        held_plain_calls: dict[int, list[int]] = {}
        self._held_plain_calls = held_plain_calls
        self._held_plain_events_heap: list[int] = []
        self._in_held_plain_heap: list[bool] = [False] * num_events

        # Live variable tracker sharing our dense 0..N-1 node index.
        self._live_tracker = LiveVariableTracker.from_indexed(
            node_to_idx,
            exec_classes,
            graph.node_outputs,
            graph.edge_consumers,
            graph.execution_hints,
        )
        self._weight_since_last_cut: int = 0
        self._prev_live_count: int = 0

        # Seed initially ready nodes (in_degree == 0) in ascending node_idx order.
        root_held: list[int] = []
        for idx in range(num_nodes):
            if in_degree[idx] != 0:
                continue
            ev_idx = handler_event[idx]
            if ev_idx >= 0:
                ready_handlers_by_event[ev_idx].append(idx)
                if external_flag[ev_idx] and not event_in_active_index[ev_idx]:
                    event_in_active_index[ev_idx] = True
                    heapq.heappush(ready_external_heap, ev_idx)
            else:
                root_held.append(idx)
        if root_held:
            held_plain_calls[-1] = root_held

    @property
    def live_tracker(self) -> LiveVariableTracker:
        """Expose underlying `LiveVariableTracker` for diagnostics and unit tests."""
        return self._live_tracker

    # ===== SortView implementation =====

    def live_count(self) -> int:
        return self._live_tracker.count_live()

    def storage_frontier_count(self) -> int:
        return self._live_tracker.count_storage_frontier()

    def consumes_live(self, node: NodeId) -> bool:
        return self._live_tracker.consumes_live(node)

    def is_retiring_or_consumes_live(self, node: NodeId) -> bool:
        return self._live_tracker.is_retiring_or_consumes_live(node)

    def storage_delta(self, node: NodeId) -> tuple[int, int]:
        return self._live_tracker.storage_delta(node)

    def cut_epoch(self) -> int:
        return self._live_tracker.cut_epoch()

    def execution_class(self, node: NodeId) -> ExecutionClass:
        idx = self._node_to_idx.get(node)
        if idx is None:
            return ExecutionClass.OPAQUE_CALL
        return self._exec_classes[idx]

    # ===== Internal engine helpers =====

    def _compute_live_delta(self, node_idx: int) -> int:
        return self._live_tracker.compute_delta_idx(node_idx)

    def _on_node_scheduled_live(self, node_idx: int) -> None:
        self._live_tracker.mark_idx_scheduled(node_idx)

    def _clear_live_state(self) -> None:
        self._live_tracker.clear_all()

    def _notify_cut(self) -> None:
        self._live_tracker.notify_cut()

    def _activate_internal_event(self, ev_idx: int) -> None:
        """Index a ready, triggered, producer-scheduled internal event for O(log E) lookup."""
        if self._event_in_active_index[ev_idx]:
            return
        prod_idx = self._producer_idx[ev_idx]
        p_frame = self._call_frame[prod_idx]
        if p_frame == -1 or not self._triggered[ev_idx]:
            return
        if not self._ready_handlers_by_event[ev_idx]:
            return

        self._event_in_active_index[ev_idx] = True
        if p_frame == 0:
            heapq.heappush(self._root_ready_internal_heap, ev_idx)
        elif self._frame_is_open[p_frame]:
            # Producer's frame is still open on the stack: this event can only be entered
            # from p_frame itself (never deeper), and p_frame cannot exit before entering it.
            heapq.heappush(self._open_frame_ready[p_frame], ev_idx)
        else:
            # Producer's frame already closed: event may be entered from root or from any
            # non-root frame whose open-event set is a subset of p_frame's path events.
            heapq.heappush(self._root_ready_internal_heap, ev_idx)
            p_path_id = self._frame_path_id[p_frame]
            self._closed_events_by_path[p_path_id].add(ev_idx)
            if not self._path_registered[p_path_id]:
                self._path_registered[p_path_id] = True
                reg_by_ev = self._registered_paths_by_ev
                frame_event = self._frame_event
                frame_parent = self._frame_parent
                f = p_frame
                while f != 0:
                    reg_by_ev[frame_event[f]].append(p_path_id)
                    f = frame_parent[f]
            compat_heap = self._compat_heap
            for waiter_path_id in self._compat_waiters[p_path_id]:
                heapq.heappush(compat_heap[waiter_path_id], ev_idx)

    def _can_enter_path(self, p_path_id: int, cur_path_id: int) -> bool:
        """Check Rule 3 subsumption (`O(cur_path_id) <= P(p_path_id)`) once per path pair."""
        self._eligibility_checks += 1
        if p_path_id == cur_path_id:
            return True
        open_depth = self._open_depth
        if self._path_depth[p_path_id] < open_depth:
            return False
        matches = 0
        f = self._path_sample_frame[p_path_id]
        open_flags = self._open_event_flags
        frame_event = self._frame_event
        frame_parent = self._frame_parent
        while f != 0:
            if open_flags[frame_event[f]]:
                matches += 1
            f = frame_parent[f]
        return matches == open_depth

    def _find_ready_event_frame(self, current_frame_idx: int) -> int:
        """Return the smallest enterable `event_idx` for `current_frame_idx`, or `-1`."""
        ready_handlers = self._ready_handlers_by_event
        active = self._event_in_active_index

        if current_frame_idx == 0:
            # 1. External events first (only enterable at root).
            ext_heap = self._ready_external_heap
            while ext_heap:
                ev_idx = heapq.heappop(ext_heap)
                while ext_heap and ext_heap[0] == ev_idx:
                    heapq.heappop(ext_heap)
                if active[ev_idx] and ready_handlers[ev_idx]:
                    return ev_idx

            # 2. Internal events (every active internal event is enterable at root).
            int_heap = self._root_ready_internal_heap
            while int_heap:
                ev_idx = heapq.heappop(int_heap)
                while int_heap and int_heap[0] == ev_idx:
                    heapq.heappop(int_heap)
                if active[ev_idx] and ready_handlers[ev_idx]:
                    return ev_idx

            # 3. Held plain calls needing a frame at root.
            held_heap = self._held_plain_events_heap
            held_map = self._held_plain_calls
            in_held = self._in_held_plain_heap
            while held_heap:
                ev_idx = heapq.heappop(held_heap)
                while held_heap and held_heap[0] == ev_idx:
                    heapq.heappop(held_heap)
                in_held[ev_idx] = False
                if held_map.get(ev_idx):
                    return ev_idx

            return -1

        # Inside a non-root frame: advance this canonical path's cursor over newly
        # registered closed producer paths containing cur_ev. Each incompatible path is
        # checked at most once across all reentries of cur_path_id.
        cur_ev = self._frame_event[current_frame_idx]
        cur_path_id = self._frame_path_id[current_frame_idx]
        reg_paths = self._registered_paths_by_ev[cur_ev]
        cursor = self._scan_cursor[cur_path_id]
        n_reg = len(reg_paths)
        compat_heap = self._compat_heap[cur_path_id]
        if cursor < n_reg:
            closed_by_path = self._closed_events_by_path
            compat_waiters = self._compat_waiters
            while cursor < n_reg:
                p_path_id = reg_paths[cursor]
                cursor += 1
                if self._can_enter_path(p_path_id, cur_path_id):
                    compat_waiters[p_path_id].append(cur_path_id)
                    for ev_idx in closed_by_path[p_path_id]:
                        if active[ev_idx] and ready_handlers[ev_idx]:
                            heapq.heappush(compat_heap, ev_idx)
            self._scan_cursor[cur_path_id] = cursor

        open_flags = self._open_event_flags

        open_heap = self._open_frame_ready[current_frame_idx]
        cand_open = -1
        while open_heap:
            ev_idx = open_heap[0]
            if active[ev_idx] and ready_handlers[ev_idx] and not open_flags[ev_idx]:
                cand_open = ev_idx
                break
            heapq.heappop(open_heap)

        cand_compat = -1
        while compat_heap:
            ev_idx = compat_heap[0]
            if active[ev_idx] and ready_handlers[ev_idx] and not open_flags[ev_idx]:
                cand_compat = ev_idx
                break
            heapq.heappop(compat_heap)

        if cand_open == -1 and cand_compat == -1:
            return -1
        if cand_compat == -1 or (cand_open != -1 and cand_open <= cand_compat):
            heapq.heappop(open_heap)
            while open_heap and open_heap[0] == cand_open:
                heapq.heappop(open_heap)
            return cand_open
        heapq.heappop(compat_heap)
        while compat_heap and compat_heap[0] == cand_compat:
            heapq.heappop(compat_heap)
        return cand_compat

    def _plain_call_place(self, node_idx: int) -> int:
        """Compute LCA of dependencies' anchor events (`-1` for root)."""
        deps = self._unique_deps[node_idx]
        if not deps:
            return -1
        call_anchor = self._call_anchor
        event_depth = self._event_depth
        event_parent = self._event_parent

        shared = call_anchor[deps[0]]
        for dep_idx in deps[1:]:
            if shared == -1:
                return -1
            other = call_anchor[dep_idx]
            if other == -1:
                return -1
            d_shared = event_depth[shared]
            d_other = event_depth[other]
            while d_shared > d_other:
                shared = event_parent[shared]
                d_shared -= 1
            while d_other > d_shared:
                other = event_parent[other]
                d_other -= 1
            while shared != other:
                shared = event_parent[shared]
                other = event_parent[other]
        return shared

    def _pull_ready_for_frame(self, frame: _ActiveFrame) -> list[int]:
        """Pull newly eligible handlers and held plain calls for `frame` in ascending order."""
        pulled: list[int] = []
        ev_idx = frame.event_idx
        scheduled = self._scheduled
        offered = frame.offered

        if ev_idx >= 0:
            handlers = self._ready_handlers_by_event[ev_idx]
            if handlers:
                self._ready_handlers_by_event[ev_idx] = []
                self._event_in_active_index[ev_idx] = False
                if not self._external_flag[ev_idx]:
                    p_frame = self._call_frame[self._producer_idx[ev_idx]]
                    if p_frame > 0:
                        self._closed_events_by_path[self._frame_path_id[p_frame]].discard(
                            ev_idx
                        )
                if len(handlers) > 1:
                    handlers.sort()
                for h_idx in handlers:
                    if not scheduled[h_idx] and h_idx not in offered:
                        offered.add(h_idx)
                        pulled.append(h_idx)

        held = self._held_plain_calls.pop(ev_idx, None)
        if held:
            if ev_idx >= 0:
                self._in_held_plain_heap[ev_idx] = False
            if len(held) > 1:
                held.sort()
            for p_idx in held:
                if not scheduled[p_idx] and p_idx not in offered:
                    offered.add(p_idx)
                    pulled.append(p_idx)

        return pulled

    def _split_and_offer(
        self,
        ready_indices: list[int],
        frame: _ActiveFrame,
        scheduler: Scheduler,
    ) -> None:
        if not ready_indices:
            return
        weights = self._weights
        idx_to_node = self._idx_to_node
        ready_free = frame.ready_free
        to_schedule: list[NodeId] = []
        for idx in ready_indices:
            if weights[idx] == 0:
                ready_free.append(idx)
            else:
                to_schedule.append(idx_to_node[idx])
        if to_schedule:
            frame.outstanding += len(to_schedule)
            scheduler.add_ready(to_schedule, self)

    def _process_dependents(self, scheduled_idx: int, frame: _ActiveFrame) -> list[int]:
        """Decrement consumer in-degrees and route newly ready nodes."""
        newly_ready: list[int] = []
        cur_ev = frame.event_idx
        offered = frame.offered
        in_degree = self._in_degree
        scheduled = self._scheduled
        handler_event = self._handler_event
        external_flag = self._external_flag
        ready_handlers = self._ready_handlers_by_event
        active_index = self._event_in_active_index

        for dep_idx in self._reverse_deps[scheduled_idx]:
            if scheduled[dep_idx]:
                continue
            rem = in_degree[dep_idx] - 1
            in_degree[dep_idx] = rem
            if rem != 0 or dep_idx in offered:
                continue

            ev_idx = handler_event[dep_idx]
            if ev_idx >= 0:
                if cur_ev == ev_idx:
                    offered.add(dep_idx)
                    newly_ready.append(dep_idx)
                else:
                    ready_handlers[ev_idx].append(dep_idx)
                    if external_flag[ev_idx]:
                        if not active_index[ev_idx]:
                            active_index[ev_idx] = True
                            heapq.heappush(self._ready_external_heap, ev_idx)
                    else:
                        self._activate_internal_event(ev_idx)
            else:
                place = self._plain_call_place(dep_idx)
                if place == cur_ev:
                    offered.add(dep_idx)
                    newly_ready.append(dep_idx)
                else:
                    self._held_plain_calls.setdefault(place, []).append(dep_idx)
                    if place >= 0 and not self._in_held_plain_heap[place]:
                        self._in_held_plain_heap[place] = True
                        heapq.heappush(self._held_plain_events_heap, place)

        return newly_ready

    def _record_triggered_events(self, node_idx: int, cur_ev: int) -> None:
        triggered_evs = self._triggered_by_node[node_idx]
        if not triggered_evs:
            return
        for ev_idx in triggered_evs:
            self._triggered[ev_idx] = True
            if self._producer_idx[ev_idx] == node_idx:
                if self._event_depth[ev_idx] == 0:
                    self._event_parent[ev_idx] = cur_ev
                    self._event_depth[ev_idx] = (
                        1 if cur_ev == -1 else self._event_depth[cur_ev] + 1
                    )
                if self._ready_handlers_by_event[ev_idx]:
                    self._activate_internal_event(ev_idx)

    def run(self, scheduler: Scheduler) -> tuple[ExecutionItem, ...]:
        """Run the iterative event-aware topological sort and return root items."""
        root_frame = _ActiveFrame(frame_idx=0, event_idx=-1)
        initial = self._pull_ready_for_frame(root_frame)
        if initial:
            self._split_and_offer(initial, root_frame, scheduler)
        stack: list[_ActiveFrame] = [root_frame]

        idx_to_node = self._idx_to_node
        idx_to_event = self._idx_to_event
        materializes = self._materializes
        scheduled = self._scheduled
        call_frame = self._call_frame
        call_anchor = self._call_anchor
        weights = self._weights
        triggered_by_node = self._triggered_by_node
        reverse_deps = self._reverse_deps
        node_to_idx = self._node_to_idx
        frame_parent = self._frame_parent
        frame_event = self._frame_event
        frame_depth = self._frame_depth
        frame_is_open = self._frame_is_open
        open_event_flags = self._open_event_flags

        cfg = self._cut_config
        trans_thresh = cfg.transition_threshold
        accum_thresh = cfg.accumulation_threshold
        force_thresh = cfg.force_threshold

        next_node_fn = scheduler.next_node
        node_item_cls = NodeItem
        cut_marker = _CUT
        live_tracker = self._live_tracker
        mark_idx_scheduled = live_tracker.mark_idx_scheduled
        compute_delta_idx = live_tracker.compute_delta_idx
        count_live = live_tracker.count_live
        clear_live = live_tracker.clear_all
        notify_cut = live_tracker.notify_cut

        while True:
            frame = stack[-1]

            # 1. Drain weight-0 free queue before consulting the scheduler.
            if frame.ready_free:
                node_idx = frame.ready_free.popleft()
            else:
                nxt = next_node_fn(self)
                if nxt is not None:
                    looked = node_to_idx.get(nxt)
                    if looked is None:
                        raise SortError(
                            f"Scheduler contract violated by {scheduler.name}: "
                            f"next_node returned {nxt}, which it was not given"
                        )
                    if scheduled[looked]:
                        raise SortError(
                            f"Scheduler contract violated by {scheduler.name}: "
                            f"next_node returned {nxt}, which is already scheduled"
                        )
                    if looked not in frame.offered:
                        raise SortError(
                            f"Scheduler contract violated by {scheduler.name}: "
                            f"next_node returned {nxt}, which it was not given"
                        )
                    frame.outstanding -= 1
                    node_idx = looked
                elif frame.outstanding > 0:
                    sample = [
                        idx_to_node[idx]
                        for idx in sorted(frame.offered)
                        if not scheduled[idx]
                    ][:8]
                    raise SortError(
                        f"Scheduler contract violated by {scheduler.name}: "
                        f"next_node returned None while holding {frame.outstanding} of the "
                        f"calls offered in this frame (first {sample}); it may return None "
                        "only when it holds no call"
                    )
                else:
                    node_idx = -1

            if node_idx != -1:
                w_node = weights[node_idx]
                if w_node != 0:
                    w_acc = self._weight_since_last_cut
                    if (
                        w_acc > force_thresh
                        or (
                            self._prev_live_count == 0
                            and (
                                w_acc > accum_thresh
                                or (
                                    w_acc > trans_thresh
                                    and compute_delta_idx(node_idx) > 0
                                )
                            )
                        )
                    ):
                        frame.items.append(cut_marker)
                        clear_live()
                        self._prev_live_count = 0
                        self._weight_since_last_cut = 0
                        notify_cut()

                frame.items.append(node_item_cls(idx_to_node[node_idx]))
                if materializes[node_idx]:
                    frame.has_materializing = True

                scheduled[node_idx] = True
                self._scheduled_count += 1
                mark_idx_scheduled(node_idx)
                self._weight_since_last_cut += w_node
                self._prev_live_count = count_live()
                call_frame[node_idx] = frame.frame_idx
                call_anchor[node_idx] = frame.event_idx

                if reverse_deps[node_idx]:
                    newly_ready = self._process_dependents(node_idx, frame)
                    if newly_ready:
                        self._split_and_offer(newly_ready, frame, scheduler)
                if triggered_by_node[node_idx]:
                    self._record_triggered_events(node_idx, frame.event_idx)
                continue

            # 2. Stall recovery: handlers or held plain calls for this frame that
            #    became ready while nested subframes executed.
            newly_subsumable = self._pull_ready_for_frame(frame)
            if newly_subsumable:
                self._split_and_offer(newly_subsumable, frame, scheduler)
                continue

            # 3. Try opening a ready event frame.
            next_ev = self._find_ready_event_frame(frame.frame_idx)
            if next_ev != -1:
                new_frame_idx = len(frame_parent)
                new_depth = frame_depth[frame.frame_idx] + 1
                frame_parent.append(frame.frame_idx)
                frame_event.append(next_ev)
                frame_depth.append(new_depth)
                frame_is_open.append(True)
                self._open_frame_ready.append([])

                trie_key = (self._frame_path_id[frame.frame_idx], next_ev)
                child_path_id = self._path_trie.get(trie_key)
                if child_path_id is None:
                    child_path_id = len(self._path_depth)
                    self._path_trie[trie_key] = child_path_id
                    self._path_depth.append(new_depth)
                    self._path_sample_frame.append(new_frame_idx)
                    self._path_registered.append(False)
                    self._closed_events_by_path.append(set())
                    self._compat_waiters.append([])
                    self._compat_heap.append([])
                    self._scan_cursor.append(0)
                self._frame_path_id.append(child_path_id)

                open_event_flags[next_ev] = True
                self._open_depth += 1

                child = _ActiveFrame(
                    frame_idx=new_frame_idx,
                    event_idx=next_ev,
                    saved_weight=self._weight_since_last_cut,
                )
                self._weight_since_last_cut = 0
                child_ready = self._pull_ready_for_frame(child)
                if child_ready:
                    self._split_and_offer(child_ready, child, scheduler)
                stack.append(child)
                continue

            # 4. No progress in this frame: exit it.
            finished = stack.pop()
            frame_is_open[finished.frame_idx] = False
            self._open_frame_ready[finished.frame_idx].clear()
            if not stack:
                break

            open_event_flags[finished.event_idx] = False
            self._open_depth -= 1

            parent = stack[-1]
            parent.items.append(
                ExecutionFrame(
                    event_id=idx_to_event[finished.event_idx],
                    items=tuple(finished.items),
                )
            )
            if finished.has_materializing:
                parent.has_materializing = True
                clear_live()
                self._weight_since_last_cut = 0
                self._prev_live_count = 0
                notify_cut()
            else:
                self._weight_since_last_cut = finished.saved_weight

        if self._scheduled_count != len(idx_to_node):
            unscheduled = [
                idx_to_node[i]
                for i in range(len(idx_to_node))
                if not scheduled[i]
            ]
            raise SortError(f"Cannot make progress. Unscheduled: {unscheduled}")

        return tuple(root_frame.items)


_DEFAULT_HEADROOM_CONFIG = HeadroomConfig()


def topological_sort(
    graph: ExecutionGraph,
    *,
    cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    headroom_config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG,
    validate: bool = True,
) -> ExecutionPlan:
    """Sort `graph` with the default `FscHeadroomScheduler` and optionally validate."""
    scheduler = FscHeadroomScheduler(config=headroom_config)
    return topological_sort_with_scheduler(
        graph,
        scheduler,
        cut_config=cut_config,
        validate=validate,
    )


def topological_sort_with_scheduler(
    graph: ExecutionGraph,
    scheduler: Scheduler,
    *,
    cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    validate: bool = True,
) -> ExecutionPlan:
    """Sort `graph` with `scheduler` and optionally validate the resulting `ExecutionPlan`."""
    validate_graph(graph)
    ctx = SortContext(graph, cut_config=cut_config)
    root = ctx.run(scheduler)
    plan = ExecutionPlan(
        root=root,
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )
    if validate:
        validate_plan(plan, graph)
    return plan
