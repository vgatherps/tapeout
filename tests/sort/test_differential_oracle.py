"""Independent brute-force differential oracle tests for sort engine, tracker, and schedulers."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Literal

from tapeout.sort import (
    CutConfig,
    CutContinuation,
    EdgeId,
    EventHandler,
    EventId,
    ExecutionClass,
    ExecutionFrame,
    ExecutionGraph,
    ExecutionHints,
    ExecutionItem,
    ExecutionPlan,
    FifoScheduler,
    FscHeadroomPolicy,
    HeadroomConfig,
    NodeId,
    NodeItem,
    PlainNode,
    topological_sort,
    topological_sort_with_scheduler,
    validate_plan,
)
from tests.sort._helpers import e, edge, n


class RefLiveTracker:
    """Independent pure-set reference live-variable & storage-frontier tracker.

    Uses plain `dict[EdgeId, set[NodeId]]` directly mirroring Breadboard's
    `live_tracker.rs` + Tapeout's `CutContinuation` clearing, with zero shared code
    or incremental counters from `LiveVariableTracker`.
    """

    def __init__(
        self,
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        execution_hints: Mapping[NodeId, ExecutionHints],
    ) -> None:
        self._outputs: dict[NodeId, set[EdgeId]] = {
            nid: set(edges) for nid, edges in node_outputs.items()
        }
        self._consumed: dict[NodeId, set[EdgeId]] = {
            nid: set(edges) for nid, edges in edge_consumers.items()
        }
        self._remaining: dict[EdgeId, set[NodeId]] = {}
        for nid, edges in edge_consumers.items():
            for ed in edges:
                self._remaining.setdefault(ed, set()).add(nid)
        self._hints = execution_hints
        self._live: set[EdgeId] = set()
        self._frontier: set[EdgeId] = set()
        self._cut_epoch: int = 0

    def _is_opaque(self, nid: NodeId) -> bool:
        hints = self._hints.get(nid)
        return hints is None or hints.execution_class is ExecutionClass.OPAQUE_CALL

    def mark_node_scheduled(self, nid: NodeId) -> None:
        for ed in self._consumed.get(nid, ()):
            rem = self._remaining.get(ed)
            if rem is not None:
                rem.discard(nid)
        for ed in self._outputs.get(nid, ()):
            if self._remaining.get(ed):
                self._live.add(ed)
                self._frontier.add(ed)
        for ed in self._consumed.get(nid, ()):
            if not self._remaining.get(ed):
                self._live.discard(ed)
                self._frontier.discard(ed)
        if self._is_opaque(nid):
            self._live.clear()

    def clear_all(self) -> None:
        self._live.clear()

    def notify_cut(self) -> None:
        self._cut_epoch += 1

    def cut_epoch(self) -> int:
        return self._cut_epoch

    def count_live(self) -> int:
        return len(self._live)

    def count_storage_frontier(self) -> int:
        return len(self._frontier)

    def live_edges(self) -> frozenset[EdgeId]:
        return frozenset(self._live)

    def consumes_live(self, nid: NodeId) -> bool:
        return bool(self._live & self._consumed.get(nid, set()))

    def compute_delta(self, nid: NodeId) -> int:
        if self._is_opaque(nid):
            return -len(self._live)
        new_live = set(self._live)
        for ed in self._outputs.get(nid, ()):
            rem = self._remaining.get(ed)
            if rem is not None and (rem - {nid}):
                new_live.add(ed)
        for ed in self._consumed.get(nid, ()):
            rem = self._remaining.get(ed)
            if rem is None or not (rem - {nid}):
                new_live.discard(ed)
        return len(new_live) - len(self._live)

    def storage_delta(self, nid: NodeId) -> tuple[int, int]:
        created = 0
        for ed in self._outputs.get(nid, ()):
            if ed in self._frontier:
                continue
            rem = self._remaining.get(ed)
            if rem is not None and (rem - {nid}):
                created += 1
        retired = 0
        for ed in self._consumed.get(nid, ()):
            if ed not in self._frontier:
                continue
            rem = self._remaining.get(ed)
            if rem is None or not (rem - {nid}):
                retired += 1
        return (created, retired)

    def is_retiring_or_consumes_live(self, nid: NodeId) -> bool:
        return self.consumes_live(nid) or self.storage_delta(nid)[1] > 0


class RefSortView:
    """Independent pure-set `SortView` backed by `RefLiveTracker`."""

    def __init__(
        self,
        tracker: RefLiveTracker,
        hints: Mapping[NodeId, ExecutionHints],
    ) -> None:
        self._tracker = tracker
        self._hints = hints

    def execution_class(self, node: NodeId) -> ExecutionClass:
        hints = self._hints.get(node)
        return ExecutionClass.OPAQUE_CALL if hints is None else hints.execution_class

    def weight(self, node: NodeId) -> int:
        hints = self._hints.get(node)
        return 1 if hints is None else hints.weight

    def materializes(self, node: NodeId) -> bool:
        hints = self._hints.get(node)
        return True if hints is None else hints.materializes

    def cut_epoch(self) -> int:
        return self._tracker.cut_epoch()

    def live_count(self) -> int:
        return self._tracker.count_live()

    def storage_frontier_count(self) -> int:
        return self._tracker.count_storage_frontier()

    def compute_delta(self, node: NodeId) -> int:
        return self._tracker.compute_delta(node)

    def consumes_live(self, node: NodeId) -> bool:
        return self._tracker.consumes_live(node)

    def is_retiring_or_consumes_live(self, node: NodeId) -> bool:
        return self._tracker.is_retiring_or_consumes_live(node)


class RefHeadroomScheduler:
    """Independent reference implementation of `FscHeadroomScheduler` using plain lists."""

    def __init__(self, config: HeadroomConfig) -> None:
        self._cfg = config
        self._cohorts: list[tuple[list[NodeId], list[NodeId]]] = []
        self._is_inline = True
        self._seen_epoch = 0
        self._opaque_run = 0

    def add_ready(self, nodes: Sequence[NodeId], view: RefSortView) -> None:
        for nid in nodes:
            if not self._cohorts or (
                len(self._cohorts[-1][0]) + len(self._cohorts[-1][1]) >= self._cfg.cohort_n
            ):
                self._cohorts.append(([], []))
            if view.execution_class(nid) is ExecutionClass.INLINE:
                self._cohorts[-1][0].append(nid)
            else:
                self._cohorts[-1][1].append(nid)

    def next_node(self, view: RefSortView) -> NodeId | None:
        if not self._cohorts:
            return None
        epoch = view.cut_epoch()
        if epoch != self._seen_epoch:
            self._seen_epoch = epoch
            self._is_inline = False
            self._opaque_run = 0

        newest = len(self._cohorts) - 1
        lower = max(0, newest - self._cfg.reach)

        if (
            not self._is_inline
            and self._opaque_run >= self._cfg.break_burst
            and view.storage_frontier_count() >= self._cfg.n_headroom
        ):
            matches: list[tuple[int, int]] = []
            for idx in range(newest, lower - 1, -1):
                for pos, nid in enumerate(self._cohorts[idx][0]):
                    if view.is_retiring_or_consumes_live(nid):
                        matches.append((idx, pos))
            if len(matches) >= self._cfg.break_chunk:
                idx, pos = matches[0]
                nid = self._cohorts[idx][0].pop(pos)
                if not self._cohorts[idx][0] and not self._cohorts[idx][1]:
                    del self._cohorts[idx]
                self._is_inline = True
                self._opaque_run = 0
                return nid

        if (
            self._is_inline
            and len(self._cohorts) > 1
            and view.storage_frontier_count() < self._cfg.frontier_cap
            and view.live_count() < self._cfg.n_headroom
        ):
            for idx in range(lower, newest):
                if self._cohorts[idx][0]:
                    nid = self._cohorts[idx][0].pop(0)
                    if not self._cohorts[idx][0] and not self._cohorts[idx][1]:
                        del self._cohorts[idx]
                    self._opaque_run = 0
                    return nid

        tail_inline, tail_opaque = self._cohorts[-1]
        if self._is_inline:
            if tail_inline:
                nid = tail_inline.pop(0)
                self._opaque_run = 0
            else:
                nid = tail_opaque.pop(0)
                self._is_inline = False
                self._opaque_run = 1
        elif tail_opaque:
            nid = tail_opaque.pop(0)
            self._opaque_run += 1
        else:
            nid = tail_inline.pop(0)
            self._is_inline = True
            self._opaque_run = 0

        if not tail_inline and not tail_opaque:
            self._cohorts.pop()
        return nid


def brute_force_breadboard_oracle(
    graph: ExecutionGraph,
    cut_config: CutConfig | None = None,
    *,
    scheduler_kind: Literal["fifo", "headroom"] = "fifo",
    headroom_config: HeadroomConfig | None = None,
) -> ExecutionPlan:
    """Independent brute-force Breadboard sort oracle using `RefLiveTracker`.

    Scans all unscheduled nodes and all events directly on every step with zero path
    trie, cursor, heap, or active-index optimizations, serving as an airtight
    differential oracle for `_SortEngine`, `LiveVariableTracker`, and both schedulers.
    """
    cfg = cut_config if cut_config is not None else CutConfig()
    all_nodes = sorted(graph.nodes.keys())
    all_events = sorted(set(graph.events.keys()) | graph.external_events)
    deps_map: dict[NodeId, frozenset[NodeId]] = {
        nid: frozenset(graph.nodes[nid]) for nid in all_nodes
    }

    tracker = RefLiveTracker(
        graph.node_outputs, graph.edge_consumers, graph.execution_hints
    )
    view = RefSortView(tracker, graph.execution_hints)
    ref_headroom = (
        RefHeadroomScheduler(
            headroom_config if headroom_config is not None else HeadroomConfig()
        )
        if scheduler_kind == "headroom"
        else None
    )
    ref_fifo: deque[NodeId] = deque()

    scheduled: set[NodeId] = set()
    call_frame: dict[NodeId, int] = {}
    call_anchor: dict[NodeId, EventId | None] = {}
    frames: list[tuple[int | None, EventId | None]] = [(None, None)]
    event_parent: dict[EventId, EventId | None] = {
        ev: None for ev in graph.external_events
    }
    event_depth: dict[EventId, int] = {ev: 1 for ev in graph.external_events}

    def frame_events(f_idx: int) -> set[EventId]:
        out: set[EventId] = set()
        curr: int | None = f_idx
        while curr is not None:
            parent_idx, ev = frames[curr]
            if ev is not None:
                out.add(ev)
            curr = parent_idx
        return out

    def lca(evs: Sequence[EventId | None]) -> EventId | None:
        if not evs:
            return None
        shared = evs[0]
        for other in evs[1:]:
            if shared is None or other is None:
                return None
            while event_depth[shared] > event_depth[other]:
                shared = event_parent[shared]
                assert shared is not None
            while event_depth[other] > event_depth[shared]:
                other = event_parent[other]
                assert other is not None
            while shared != other:
                shared = event_parent[shared]
                other = event_parent[other]
                if shared is None or other is None:
                    return None
        return shared

    def plain_place(nid: NodeId) -> EventId | None:
        return lca([call_anchor[d] for d in deps_map[nid]])

    def deps_satisfied(nid: NodeId) -> bool:
        return deps_map[nid].issubset(scheduled)

    def node_weight(nid: NodeId) -> int:
        hints = graph.execution_hints.get(nid)
        return 1 if hints is None else hints.weight

    def node_materializes(nid: NodeId) -> bool:
        hints = graph.execution_hints.get(nid)
        return True if hints is None else hints.materializes

    weight_since_cut = 0
    prev_live = 0

    def run_frame(
        f_idx: int, cur_ev: EventId | None, saved_weight: int
    ) -> tuple[list[ExecutionItem], bool]:
        nonlocal weight_since_cut, prev_live
        items: list[ExecutionItem] = []
        ready_free: deque[NodeId] = deque()
        offered: set[NodeId] = set()
        has_mat = False

        def offer(nodes: Sequence[NodeId]) -> None:
            to_sched: list[NodeId] = []
            for nid in nodes:
                offered.add(nid)
                if node_weight(nid) == 0:
                    ready_free.append(nid)
                else:
                    to_sched.append(nid)
            if to_sched:
                if ref_headroom is not None:
                    ref_headroom.add_ready(to_sched, view)
                else:
                    ref_fifo.extend(to_sched)

        def pull_for_frame() -> list[NodeId]:
            handlers: list[NodeId] = []
            plains: list[NodeId] = []
            for nid in all_nodes:
                if nid in scheduled or nid in offered or not deps_satisfied(nid):
                    continue
                nt = graph.node_types[nid]
                if isinstance(nt, EventHandler):
                    if cur_ev is not None and nt.event == cur_ev:
                        handlers.append(nid)
                elif plain_place(nid) == cur_ev:
                    plains.append(nid)
            return handlers + plains

        def has_ready_handler(ev: EventId) -> bool:
            for nid in all_nodes:
                if nid in scheduled or not deps_satisfied(nid):
                    continue
                nt = graph.node_types[nid]
                if isinstance(nt, EventHandler) and nt.event == ev:
                    return True
            return False

        def find_next_event() -> EventId | None:
            if f_idx == 0:
                for ev in all_events:
                    if ev in graph.external_events and has_ready_handler(ev):
                        return ev
                for ev in all_events:
                    if (
                        ev in graph.events
                        and graph.events[ev] in scheduled
                        and has_ready_handler(ev)
                    ):
                        return ev
                held_events: list[EventId] = []
                for nid in all_nodes:
                    if nid in scheduled or not deps_satisfied(nid):
                        continue
                    if isinstance(graph.node_types[nid], PlainNode):
                        place = plain_place(nid)
                        if place is not None:
                            held_events.append(place)
                return min(held_events) if held_events else None

            open_set = frame_events(f_idx)
            for ev in all_events:
                if ev not in graph.events or ev in open_set:
                    continue
                prod = graph.events[ev]
                if prod not in scheduled:
                    continue
                if not open_set.issubset(frame_events(call_frame[prod])):
                    continue
                if has_ready_handler(ev):
                    return ev
            return None

        offer(pull_for_frame())

        while True:
            if ready_free:
                nid: NodeId | None = ready_free.popleft()
            elif ref_headroom is not None:
                nid = ref_headroom.next_node(view)
            elif ref_fifo:
                nid = ref_fifo.popleft()
            else:
                nid = None

            if nid is None:
                pulled = pull_for_frame()
                if pulled:
                    offer(pulled)
                    continue
                next_ev = find_next_event()
                if next_ev is not None:
                    child_idx = len(frames)
                    frames.append((f_idx, next_ev))
                    parent_weight = weight_since_cut
                    weight_since_cut = 0
                    child_items, child_mat = run_frame(child_idx, next_ev, parent_weight)
                    items.append(
                        ExecutionFrame(event_id=next_ev, items=tuple(child_items))
                    )
                    if child_mat:
                        has_mat = True
                        tracker.clear_all()
                        weight_since_cut = 0
                        prev_live = 0
                        tracker.notify_cut()
                    else:
                        weight_since_cut = parent_weight
                    continue
                break

            w = node_weight(nid)
            if w != 0 and (
                weight_since_cut > cfg.force_threshold
                or (
                    prev_live == 0
                    and (
                        weight_since_cut > cfg.accumulation_threshold
                        or (
                            weight_since_cut > cfg.transition_threshold
                            and tracker.compute_delta(nid) > 0
                        )
                    )
                )
            ):
                items.append(CutContinuation())
                tracker.clear_all()
                prev_live = 0
                weight_since_cut = 0
                tracker.notify_cut()

            items.append(NodeItem(nid))
            if node_materializes(nid):
                has_mat = True
            scheduled.add(nid)
            tracker.mark_node_scheduled(nid)
            weight_since_cut += w
            prev_live = tracker.count_live()
            call_frame[nid] = f_idx
            call_anchor[nid] = cur_ev

            for ev_id in graph.node_types[nid].triggered_events:
                if graph.events.get(ev_id) == nid and ev_id not in event_depth:
                    event_parent[ev_id] = cur_ev
                    event_depth[ev_id] = 1 if cur_ev is None else event_depth[cur_ev] + 1

            newly_ready: list[NodeId] = []
            for cand in all_nodes:
                if cand in scheduled or cand in offered or nid not in deps_map[cand]:
                    continue
                if not deps_satisfied(cand):
                    continue
                nt = graph.node_types[cand]
                if isinstance(nt, EventHandler):
                    if cur_ev is not None and nt.event == cur_ev:
                        newly_ready.append(cand)
                elif plain_place(cand) == cur_ev:
                    newly_ready.append(cand)
            if newly_ready:
                offer(newly_ready)

        del saved_weight
        return items, has_mat

    root_items, _ = run_frame(0, None, 0)
    return ExecutionPlan(
        root=tuple(root_items),
        node_types=dict(graph.node_types),
        events=dict(graph.events),
        external_events=frozenset(graph.external_events),
    )


def _make_seeded_differential_graph(seed: int) -> ExecutionGraph:
    rng = random.Random(20_000 + seed)
    g = ExecutionGraph()
    num_ext = rng.randint(1, 4)
    for ev_id in range(1, num_ext + 1):
        g.add_external_event(e(ev_id))

    available_events: list[EventId] = [e(i) for i in range(1, num_ext + 1)]
    next_ev = num_ext + 1
    next_edge = 1
    num_nodes = rng.randint(8, 36)

    for i in range(1, num_nodes + 1):
        k = rng.randint(0, min(4, i - 1))
        deps = [n(d) for d in rng.sample(range(1, i), k)] if k > 0 else []
        g.add_node(n(i), deps)
        hint_roll = rng.random()
        if hint_roll < 0.5:
            g.set_hints(n(i), ExecutionHints.inline())
        elif hint_roll < 0.65:
            g.set_hints(n(i), ExecutionHints.synthetic())
        elif hint_roll < 0.72:
            g.set_hints(
                n(i),
                ExecutionHints(
                    execution_class=ExecutionClass.INLINE, weight=0, materializes=True
                ),
            )

        if rng.random() < 0.65:
            ed = edge(next_edge)
            next_edge += 1
            g.add_output_edge(n(i), ed)
            if rng.random() < 0.1:
                g.add_consumed_edge(n(i), ed)
        for dep in deps:
            for dep_edge in g.node_outputs.get(dep, ()):
                if rng.random() < 0.7:
                    g.add_consumed_edge(n(i), dep_edge)

        emitted: list[EventId] = []
        num_emit = rng.choices([0, 1, 2], weights=[68, 26, 6])[0]
        for _ in range(num_emit):
            ev = e(next_ev)
            next_ev += 1
            g.add_event(ev, n(i))
            emitted.append(ev)

        if available_events and rng.random() < 0.5:
            g.set_node_type(
                n(i),
                EventHandler(
                    event=rng.choice(available_events),
                    triggered_events=tuple(emitted),
                ),
            )
        elif emitted:
            g.set_node_type(n(i), PlainNode(triggered_events=tuple(emitted)))

        available_events.extend(emitted)

    return g


def test_200_seeded_graphs_differential_against_bruteforce_oracle() -> None:
    cut_cfg = CutConfig(
        transition_threshold=4,
        accumulation_threshold=8,
        force_threshold=16,
    )
    tight_headroom = HeadroomConfig(
        cohort_n=4,
        frontier_cap=6,
        n_headroom=3,
        reach=2,
        break_burst=2,
        break_chunk=2,
    )
    tight_policy = FscHeadroomPolicy(tight_headroom)

    for seed in range(200):
        g = _make_seeded_differential_graph(seed)

        # 1. FIFO scheduler vs brute-force FIFO oracle with independent RefLiveTracker.
        expected_fifo = brute_force_breadboard_oracle(
            g, cut_config=cut_cfg, scheduler_kind="fifo"
        )
        actual_fifo = topological_sort_with_scheduler(
            g, FifoScheduler(), cut_config=cut_cfg
        )
        validate_plan(expected_fifo, g)
        assert actual_fifo == expected_fifo, f"FIFO mismatch on seed {seed}"

        # 2. FscHeadroomScheduler (default config) vs brute-force headroom oracle.
        expected_headroom = brute_force_breadboard_oracle(
            g, cut_config=cut_cfg, scheduler_kind="headroom"
        )
        actual_headroom = topological_sort(g, cut_config=cut_cfg)
        validate_plan(expected_headroom, g)
        assert actual_headroom == expected_headroom, f"Headroom mismatch on seed {seed}"

        # 3. Tight HeadroomConfig reused across all 200 seeds (also exercises session isolation!).
        expected_tight = brute_force_breadboard_oracle(
            g,
            cut_config=cut_cfg,
            scheduler_kind="headroom",
            headroom_config=tight_headroom,
        )
        actual_tight = topological_sort_with_scheduler(
            g, tight_policy, cut_config=cut_cfg
        )
        validate_plan(expected_tight, g)
        assert actual_tight == expected_tight, f"Tight headroom mismatch on seed {seed}"
