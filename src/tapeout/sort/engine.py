"""Event-aware topological sort engine with dense internal indexing."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from tapeout.sort._event_index import _FramePathIndex
from tapeout.sort.live_tracker import LiveVariableTracker
from tapeout.sort.scheduler import (
    _DEFAULT_HEADROOM_CONFIG,
    FscHeadroomScheduler,
    HeadroomConfig,
    Scheduler,
    SchedulerFactory,
    SortView,
)
from tapeout.sort.types import (
    CutContinuation,
    EdgeId,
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
_CUT = CutContinuation()


@dataclass(frozen=True)
class SortStats:
    """Internal instrumentation counters captured by `_sort_with_stats`."""

    eligibility_checks: int
    frame_parent_visits: int
    peak_retained_heap_entries: int
    final_retained_heap_entries: int
    peak_tracked_event_entries: int = 0
    maintenance_edge_ops: int = 0


<<<<<<< HEAD
def _validate_nodes_and_deps(graph: ExecutionGraph) -> None:
    """Verify node/node_types parity and that every dependency target exists."""
=======
def validate_graph(graph: ExecutionGraph) -> None:
    """Validate structural graph invariants before sorting.

    Enforces all pre-sort checks:
    1. Every node in `graph.nodes` has an entry in `graph.node_types` (and vice versa),
       and every dependency references an existing node in `graph.nodes`.
    2. Every `EventHandler`'s event exists in `graph.events` or `graph.external_events`.
    3. Every triggered event on any node exists in `graph.events` or `graph.external_events`.
    4. Every registered internal event's producer exists in `graph.nodes`, actually
       triggers that event, and is not also registered as an external event.
    5. Every `ExecutionHints.weight` is a non-negative `int` (excluding `bool`).
    6. All keys in `graph.node_outputs` and `graph.edge_consumers` exist in `graph.nodes`,
       and each `EdgeId` is produced by at most one `NodeId`.
    """
    # 1. Node dependencies and node_types coverage.
>>>>>>> 9eea59b (feat(sort): add O(1) LiveVariableTracker and session-isolated FscHeadroomScheduler)
    for node_id, deps in graph.nodes.items():
        if node_id not in graph.node_types:
            raise SortError(f"Node {node_id} is missing from node_types")
        for dep in deps:
            if dep not in graph.nodes:
                raise SortError(f"Node {node_id} depends on non-existent node {dep}")

    for node_id in graph.node_types:
        if node_id not in graph.nodes:
            raise SortError(f"Node {node_id} in node_types is missing from nodes")


def _validate_events(graph: ExecutionGraph) -> None:
    """Verify handler events, triggered events, and internal-event producers."""
    all_events: set[EventId] = set(graph.events.keys()) | graph.external_events
    matched_events: set[EventId] = set()
    for node_id, node_type in graph.node_types.items():
        if isinstance(node_type, EventHandler) and node_type.event not in all_events:
            raise SortError(f"Node {node_id} requires non-existent event {node_type.event}")
        for event_id in node_type.triggered_events:
            if event_id not in all_events:
                raise SortError(f"Node {node_id} triggers unknown event {event_id}")
            if graph.events.get(event_id) == node_id:
                matched_events.add(event_id)

    for event_id, producer_node in graph.events.items():
        if producer_node not in graph.nodes:
            raise SortError(f"Event {event_id} produced by non-existent node {producer_node}")
        if event_id not in matched_events:
            raise SortError(
                f"Event {event_id} has producer {producer_node} "
                "but that node does not trigger it"
            )
        if event_id in graph.external_events:
            raise SortError(
                f"Event {event_id} is registered both as external and as "
                f"produced by {producer_node}"
            )


def _validate_hints_and_edges(graph: ExecutionGraph) -> None:
    """Verify execution-hint weights and node_outputs/edge_consumers node references."""
    for node_id, hints in graph.execution_hints.items():
        if (
            isinstance(hints.weight, bool)
            or not isinstance(hints.weight, int)
            or hints.weight < 0
        ):
            raise SortError(
                f"Node {node_id} has invalid weight {hints.weight!r} "
                "(must be a non-negative int)"
            )

<<<<<<< HEAD
    for node_id in graph.node_outputs:
=======
    # 6. Data-edge metadata keys belong to graph.nodes; each EdgeId has <= 1 producer.
    edge_producer: dict[EdgeId, NodeId] = {}
    for node_id, outputs in graph.node_outputs.items():
>>>>>>> 9eea59b (feat(sort): add O(1) LiveVariableTracker and session-isolated FscHeadroomScheduler)
        if node_id not in graph.nodes:
            raise SortError(f"Node {node_id} in node_outputs is missing from nodes")
        for edge_id in outputs:
            prev_producer = edge_producer.get(edge_id)
            if prev_producer is not None and prev_producer != node_id:
                raise SortError(
                    f"Edge {edge_id} has multiple producers: {prev_producer} and {node_id}"
                )
            edge_producer[edge_id] = node_id
    for node_id in graph.edge_consumers:
        if node_id not in graph.nodes:
            raise SortError(f"Node {node_id} in edge_consumers is missing from nodes")


def validate_graph(graph: ExecutionGraph) -> None:
    """Validate structural graph invariants before sorting."""
    _validate_nodes_and_deps(graph)
    _validate_events(graph)
    _validate_hints_and_edges(graph)


class _IndexedGraph:
    """Immutable dense `0..N-1` node and `0..E-1` event representation of a graph."""

    def __init__(self, graph: ExecutionGraph) -> None:
        idx_to_node: list[NodeId] = sorted(graph.nodes.keys())
        node_to_idx: dict[NodeId, int] = {nid: idx for idx, nid in enumerate(idx_to_node)}
        num_nodes = len(idx_to_node)

        idx_to_event: list[EventId] = sorted(set(graph.events.keys()) | graph.external_events)
        event_to_idx: dict[EventId, int] = {ev: idx for idx, ev in enumerate(idx_to_event)}
        num_events = len(idx_to_event)

        unique_deps: list[tuple[int, ...]] = [()] * num_nodes
        initial_in_degree: list[int] = [0] * num_nodes
        reverse_deps: list[list[int]] = [[] for _ in range(num_nodes)]
        weights: list[int] = [1] * num_nodes
        materializes: list[bool] = [True] * num_nodes
        exec_classes: list[ExecutionClass] = [ExecutionClass.OPAQUE_CALL] * num_nodes
        handler_event: list[int] = [-1] * num_nodes
        triggered_by_node: list[tuple[int, ...]] = [()] * num_nodes

        for idx, nid in enumerate(idx_to_node):
            raw_deps = graph.nodes[nid]
            if raw_deps:
                dedup = tuple(sorted({node_to_idx[dep] for dep in raw_deps}))
                unique_deps[idx] = dedup
                initial_in_degree[idx] = len(dedup)
                for dep_idx in dedup:
                    reverse_deps[dep_idx].append(idx)

            hints = graph.execution_hints.get(nid)
            if hints is not None:
                weights[idx] = hints.weight
                materializes[idx] = hints.materializes
                exec_classes[idx] = hints.execution_class

            node_type = graph.node_types[nid]
            if isinstance(node_type, EventHandler):
                handler_event[idx] = event_to_idx[node_type.event]
            if node_type.triggered_events:
                triggered_by_node[idx] = tuple(
                    event_to_idx[ev] for ev in node_type.triggered_events
                )

        external_flag: list[bool] = [False] * num_events
        producer_idx: list[int] = [-1] * num_events
        for ev in graph.external_events:
            external_flag[event_to_idx[ev]] = True
        for ev, prod_nid in graph.events.items():
            producer_idx[event_to_idx[ev]] = node_to_idx[prod_nid]

        self.idx_to_node = idx_to_node
        self.node_to_idx = node_to_idx
        self.idx_to_event = idx_to_event
        self.event_to_idx = event_to_idx
        self.num_nodes = num_nodes
        self.num_events = num_events
        self.unique_deps = unique_deps
        self.initial_in_degree = initial_in_degree
        self.reverse_deps = reverse_deps
        self.weights = weights
        self.materializes = materializes
        self.exec_classes = exec_classes
        self.handler_event = handler_event
        self.triggered_by_node = triggered_by_node
        self.external_flag = external_flag
        self.producer_idx = producer_idx


class _CutTracker:
    """Continuation-cut weight and epoch accounting across frame entries and exits."""

    def __init__(self, config: CutConfig) -> None:
        self._config = config
        self.weight_since_last_cut: int = 0
        self.prev_live_count: int = 0
        self.cut_epoch: int = 0

    def should_cut(self, node_weight: int, live_delta: Callable[[], int] | None = None) -> bool:
        """Return whether a `CutContinuation` should be emitted before a node."""
        if node_weight == 0:
            return False
        w_acc = self.weight_since_last_cut
        if w_acc > self._config.force_threshold:
            return True
        if self.prev_live_count != 0:
            return False
        if w_acc > self._config.accumulation_threshold:
            return True
        return (
            w_acc > self._config.transition_threshold
            and live_delta is not None
            and live_delta() > 0
        )

    def on_cut(self) -> None:
        self.weight_since_last_cut = 0
        self.prev_live_count = 0
        self.cut_epoch += 1

    def on_node_scheduled(self, node_weight: int, live_count: int) -> None:
        self.weight_since_last_cut += node_weight
        self.prev_live_count = live_count

    def on_frame_enter(self) -> int:
        saved = self.weight_since_last_cut
        self.weight_since_last_cut = 0
        return saved

    def on_frame_exit(self, saved_weight: int, *, has_materializing: bool) -> None:
        if has_materializing:
            self.weight_since_last_cut = 0
            self.prev_live_count = 0
            self.cut_epoch += 1
        else:
            self.weight_since_last_cut = saved_weight


class _SortView:
    """Thin read-only `SortView` facade passed to schedulers."""

    def __init__(
        self,
        indexed: _IndexedGraph,
        cut_tracker: _CutTracker,
        live_tracker: LiveVariableTracker,
    ) -> None:
        self._indexed = indexed
        self._cut_tracker = cut_tracker
        self._live_tracker = live_tracker

    def execution_class(self, node: NodeId) -> ExecutionClass:
        idx = self._indexed.node_to_idx.get(node)
        if idx is None:
            return ExecutionClass.OPAQUE_CALL
        return self._indexed.exec_classes[idx]

    def weight(self, node: NodeId) -> int:
        idx = self._indexed.node_to_idx.get(node)
        if idx is None:
            return 1
        return self._indexed.weights[idx]

    def materializes(self, node: NodeId) -> bool:
        idx = self._indexed.node_to_idx.get(node)
        if idx is None:
            return True
        return self._indexed.materializes[idx]

    def cut_epoch(self) -> int:
        return self._cut_tracker.cut_epoch

    def live_count(self) -> int:
        return self._live_tracker.count_live()

    def storage_frontier_count(self) -> int:
        return self._live_tracker.count_storage_frontier()

    def compute_delta(self, node: NodeId) -> int:
        return self._live_tracker.compute_delta(node)

    def consumes_live(self, node: NodeId) -> bool:
        return self._live_tracker.consumes_live(node)

    def is_retiring_or_consumes_live(self, node: NodeId) -> bool:
        return self._live_tracker.is_retiring_or_consumes_live(node)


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


class _SortEngine:
    """Single-use event-aware topological sort engine."""

    def __init__(
        self,
        graph: ExecutionGraph,
        *,
        cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    ) -> None:
        indexed = _IndexedGraph(graph)
        self._indexed = indexed
        self._cut_tracker = _CutTracker(cut_config)
        self._live_tracker = LiveVariableTracker(
            graph.node_outputs,
            graph.edge_consumers,
            graph.execution_hints,
        )
        self._view = _SortView(indexed, self._cut_tracker, self._live_tracker)
        self._event_index = _FramePathIndex(
            num_events=indexed.num_events,
            external_flag=indexed.external_flag,
            producer_idx=indexed.producer_idx,
        )
        self._has_run: bool = False

        # Mutable per-node scheduling state.
        self._in_degree: list[int] = list(indexed.initial_in_degree)
        self._scheduled: list[bool] = [False] * indexed.num_nodes
        self._scheduled_count: int = 0
        self._call_frame: list[int] = [-1] * indexed.num_nodes
        self._call_anchor: list[int] = [-1] * indexed.num_nodes

        # Mutable per-event lineage state (for plain-call LCA).
        self._triggered: list[bool] = list(indexed.external_flag)
        self._event_parent: list[int] = [-1] * indexed.num_events
        self._event_depth: list[int] = [
            1 if is_ext else 0 for is_ext in indexed.external_flag
        ]

        # Held plain calls keyed by place event_idx (-1 for root, 0..E-1 for event).
        self._held_plain_calls: dict[int, list[int]] = {}

        # Seed initially ready nodes (in_degree == 0) in ascending node_idx order.
        root_held: list[int] = []
        for idx in range(indexed.num_nodes):
            if self._in_degree[idx] != 0:
                continue
            ev_idx = indexed.handler_event[idx]
            if ev_idx >= 0:
                self._event_index.add_ready_handler(
                    ev_idx, idx, self._call_frame, self._triggered
                )
            else:
                root_held.append(idx)
        if root_held:
            self._held_plain_calls[-1] = root_held

    def run(self, scheduler: Scheduler) -> tuple[ExecutionItem, ...]:
        """Run the iterative event-aware topological sort once and return root items."""
        if self._has_run:
            raise SortError("SortEngine instance has already been run")
        self._has_run = True

        root_frame = _ActiveFrame(frame_idx=0, event_idx=-1)
        self._offer_ready(self._pull_ready_for_frame(root_frame), root_frame, scheduler)
        stack: list[_ActiveFrame] = [root_frame]

        while stack:
            frame = stack[-1]
            node_idx = self._pop_next_node(frame, scheduler)
            if node_idx != -1:
                self._schedule_node(node_idx, frame, scheduler)
                continue

            # Stall recovery: pull handlers/plain calls unlocked while subframes ran.
            newly_subsumable = self._pull_ready_for_frame(frame)
            if newly_subsumable:
                self._offer_ready(newly_subsumable, frame, scheduler)
                continue

            # Try entering the smallest eligible event frame.
            next_ev = self._event_index.find_next_event(
                frame.frame_idx, self._held_plain_calls
            )
            if next_ev != -1:
                stack.append(self._enter_frame(frame, next_ev, scheduler))
                continue

            # No further progress possible in this frame: exit it.
            self._exit_frame(stack)

        if self._scheduled_count != self._indexed.num_nodes:
            unscheduled = [
                self._indexed.idx_to_node[i]
                for i in range(self._indexed.num_nodes)
                if not self._scheduled[i]
            ]
            raise SortError(f"Cannot make progress. Unscheduled: {unscheduled}")

        return tuple(root_frame.items)

    def _pop_next_node(self, frame: _ActiveFrame, scheduler: Scheduler) -> int:
        if frame.ready_free:
            return frame.ready_free.popleft()

        nxt = scheduler.next_node(self._view)
        if nxt is None:
            if frame.outstanding > 0:
                sample = [
                    self._indexed.idx_to_node[idx]
                    for idx in sorted(frame.offered)
                    if not self._scheduled[idx]
                ][:8]
                raise SortError(
                    f"Scheduler contract violated by {scheduler.name}: "
                    f"next_node returned None while holding {frame.outstanding} of the "
                    f"calls offered in this frame (first {sample}); it may return None "
                    "only when it holds no call"
                )
            return -1

        looked = self._indexed.node_to_idx.get(nxt)
        if looked is None or looked not in frame.offered:
            raise SortError(
                f"Scheduler contract violated by {scheduler.name}: "
                f"next_node returned {nxt}, which it was not given"
            )
        if self._scheduled[looked]:
            raise SortError(
                f"Scheduler contract violated by {scheduler.name}: "
                f"next_node returned {nxt}, which is already scheduled"
            )
        frame.outstanding -= 1
        return looked

    def _schedule_node(
        self,
        node_idx: int,
        frame: _ActiveFrame,
        scheduler: Scheduler,
    ) -> None:
        indexed = self._indexed
        node_id = indexed.idx_to_node[node_idx]
        w_node = indexed.weights[node_idx]
        live_tracker = self._live_tracker

        if self._cut_tracker.should_cut(
            w_node, lambda: live_tracker.compute_delta(node_id)
        ):
            frame.items.append(_CUT)
            live_tracker.clear_all()
            self._cut_tracker.on_cut()

        frame.items.append(NodeItem(node_id))
        if indexed.materializes[node_idx]:
            frame.has_materializing = True

        self._scheduled[node_idx] = True
        self._scheduled_count += 1
        live_tracker.mark_node_scheduled(node_id)
        self._cut_tracker.on_node_scheduled(w_node, live_tracker.count_live())
        self._call_frame[node_idx] = frame.frame_idx
        self._call_anchor[node_idx] = frame.event_idx

        if indexed.reverse_deps[node_idx]:
            newly_ready = self._process_dependents(node_idx, frame)
            if newly_ready:
                self._offer_ready(newly_ready, frame, scheduler)
        if indexed.triggered_by_node[node_idx]:
            self._record_triggered_events(node_idx, frame.event_idx)

    def _enter_frame(
        self,
        parent_frame: _ActiveFrame,
        ev_idx: int,
        scheduler: Scheduler,
    ) -> _ActiveFrame:
        new_frame_idx = self._event_index.enter_frame(parent_frame.frame_idx, ev_idx)
        saved_weight = self._cut_tracker.on_frame_enter()
        child = _ActiveFrame(
            frame_idx=new_frame_idx,
            event_idx=ev_idx,
            saved_weight=saved_weight,
        )
        self._offer_ready(self._pull_ready_for_frame(child), child, scheduler)
        return child

    def _exit_frame(self, stack: list[_ActiveFrame]) -> None:
        finished = stack.pop()
        self._event_index.exit_frame(finished.frame_idx, finished.event_idx)
        if not stack:
            return

        parent = stack[-1]
        parent.items.append(
            ExecutionFrame(
                event_id=self._indexed.idx_to_event[finished.event_idx],
                items=tuple(finished.items),
            )
        )
        if finished.has_materializing:
            parent.has_materializing = True
            self._live_tracker.clear_all()
        self._cut_tracker.on_frame_exit(
            finished.saved_weight, has_materializing=finished.has_materializing
        )

    def _plain_call_place(self, node_idx: int) -> int:
        """Compute LCA of dependencies' anchor events (`-1` for root)."""
        deps = self._indexed.unique_deps[node_idx]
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
            handlers = self._event_index.pull_handlers(ev_idx)
            if len(handlers) > 1:
                handlers.sort()
            for h_idx in handlers:
                if not scheduled[h_idx] and h_idx not in offered:
                    offered.add(h_idx)
                    pulled.append(h_idx)

        held = self._held_plain_calls.pop(ev_idx, None)
        if held:
            if len(held) > 1:
                held.sort()
            for p_idx in held:
                if not scheduled[p_idx] and p_idx not in offered:
                    offered.add(p_idx)
                    pulled.append(p_idx)

        return pulled

    def _offer_ready(
        self,
        ready_indices: list[int],
        frame: _ActiveFrame,
        scheduler: Scheduler,
    ) -> None:
        if not ready_indices:
            return
        weights = self._indexed.weights
        idx_to_node = self._indexed.idx_to_node
        to_schedule: list[NodeId] = []
        for idx in ready_indices:
            if weights[idx] == 0:
                frame.ready_free.append(idx)
            else:
                to_schedule.append(idx_to_node[idx])
        if to_schedule:
            frame.outstanding += len(to_schedule)
            scheduler.add_ready(to_schedule, self._view)

    def _process_dependents(self, scheduled_idx: int, frame: _ActiveFrame) -> list[int]:
        """Decrement consumer in-degrees and route newly ready nodes."""
        newly_ready: list[int] = []
        cur_ev = frame.event_idx
        offered = frame.offered
        in_degree = self._in_degree
        scheduled = self._scheduled
        handler_event = self._indexed.handler_event

        for dep_idx in self._indexed.reverse_deps[scheduled_idx]:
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
                    self._event_index.add_ready_handler(
                        ev_idx, dep_idx, self._call_frame, self._triggered
                    )
            else:
                place = self._plain_call_place(dep_idx)
                if place == cur_ev:
                    offered.add(dep_idx)
                    newly_ready.append(dep_idx)
                else:
                    self._held_plain_calls.setdefault(place, []).append(dep_idx)
                    self._event_index.mark_held_plain_event(place)

        return newly_ready

    def _record_triggered_events(self, node_idx: int, cur_ev: int) -> None:
        producer_idx = self._indexed.producer_idx
        for ev_idx in self._indexed.triggered_by_node[node_idx]:
            self._triggered[ev_idx] = True
            if producer_idx[ev_idx] == node_idx:
                if self._event_depth[ev_idx] == 0:
                    self._event_parent[ev_idx] = cur_ev
                    self._event_depth[ev_idx] = (
                        1 if cur_ev == -1 else self._event_depth[cur_ev] + 1
                    )
                if self._event_index.ready_handlers_by_event[ev_idx]:
                    self._event_index.activate_internal_event(
                        ev_idx, self._call_frame, self._triggered
                    )


def _resolve_scheduler(
    scheduler: Scheduler | SchedulerFactory | None,
    headroom_config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG,
) -> Scheduler:
    if scheduler is None:
        resolved: Scheduler = FscHeadroomScheduler(config=headroom_config)
    elif callable(scheduler):
        resolved = scheduler()
    else:
        resolved = scheduler

    if isinstance(resolved, FscHeadroomScheduler):
        if resolved._bound_to_sort:
            raise SortError(
                f"{resolved.name} instances are single-use and cannot be reused across "
                "sorts; pass FscHeadroomPolicy(...) or a zero-argument SchedulerFactory "
                "(e.g. lambda: FscHeadroomScheduler(...)) instead"
            )
        resolved._bound_to_sort = True
    return resolved


def _build_plan(graph: ExecutionGraph, root: tuple[ExecutionItem, ...]) -> ExecutionPlan:
    return ExecutionPlan(
        root=root,
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )


def topological_sort(
    graph: ExecutionGraph,
    *,
    scheduler: Scheduler | SchedulerFactory | None = None,
    cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    headroom_config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG,
    validate: bool = True,
) -> ExecutionPlan:
    """Sort `graph` with `scheduler` (default `FscHeadroomScheduler`) and optionally validate."""
    validate_graph(graph)
    engine = _SortEngine(graph, cut_config=cut_config)
    root = engine.run(_resolve_scheduler(scheduler, headroom_config))
    plan = _build_plan(graph, root)
    if validate:
        validate_plan(plan, graph)
    return plan


def topological_sort_with_scheduler(
    graph: ExecutionGraph,
    scheduler: Scheduler | SchedulerFactory,
    *,
    cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    validate: bool = True,
) -> ExecutionPlan:
    """Sort `graph` with an explicit scheduler instance or zero-argument `SchedulerFactory`."""
    return topological_sort(
        graph,
        scheduler=scheduler,
        cut_config=cut_config,
        validate=validate,
    )


class _StatsProbeScheduler:
    """Internal wrapper sampling peak heap retention during `_sort_with_stats`."""

    def __init__(
        self,
        inner: Scheduler,
        event_index: _FramePathIndex,
        tracked_ev_idx: int,
    ) -> None:
        self._inner = inner
        self._event_index = event_index
        self._tracked_ev_idx = tracked_ev_idx
        self.peak_retained: int = 0
        self.peak_tracked_event: int = 0

    @property
    def name(self) -> str:
        return self._inner.name

    def _sample(self) -> None:
        retained = self._event_index.retained_internal_heap_entries()
        if retained > self.peak_retained:
            self.peak_retained = retained
        if self._tracked_ev_idx >= 0:
            ev_entries = self._event_index.count_event_heap_entries(self._tracked_ev_idx)
            if ev_entries > self.peak_tracked_event:
                self.peak_tracked_event = ev_entries

    def add_ready(self, nodes: list[NodeId], view: SortView) -> None:
        self._sample()
        self._inner.add_ready(nodes, view)

    def next_node(self, view: SortView) -> NodeId | None:
        self._sample()
        return self._inner.next_node(view)


def _sort_with_stats(
    graph: ExecutionGraph,
    *,
    scheduler: Scheduler | SchedulerFactory | None = None,
    cut_config: CutConfig = _DEFAULT_CUT_CONFIG,
    headroom_config: HeadroomConfig = _DEFAULT_HEADROOM_CONFIG,
    validate: bool = True,
    track_event: EventId | None = None,
) -> tuple[ExecutionPlan, SortStats]:
    """Internal helper returning `(ExecutionPlan, SortStats)` for scaling tests."""
    validate_graph(graph)
    engine = _SortEngine(graph, cut_config=cut_config)
    tracked_idx = (
        engine._indexed.event_to_idx.get(track_event, -1)
        if track_event is not None
        else -1
    )
    probe = _StatsProbeScheduler(
        _resolve_scheduler(scheduler, headroom_config), engine._event_index, tracked_idx
    )
    root = engine.run(probe)
    plan = _build_plan(graph, root)
    if validate:
        validate_plan(plan, graph)
    stats = SortStats(
        eligibility_checks=engine._event_index.eligibility_checks,
        frame_parent_visits=engine._event_index.frame_parent_visits,
        peak_retained_heap_entries=probe.peak_retained,
        final_retained_heap_entries=engine._event_index.retained_internal_heap_entries(),
        peak_tracked_event_entries=probe.peak_tracked_event,
        maintenance_edge_ops=engine._live_tracker._maintenance_edge_ops,
    )
    return plan, stats
