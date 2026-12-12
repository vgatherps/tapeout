"""Refcounted live-variable and storage-frontier tracker for topological sort."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from tapeout.sort.types import EdgeId, ExecutionClass, ExecutionHints, NodeId


class LiveVariableTracker:
    """Tracks register-live edges and storage-frontier edges during scheduling.

    - `live_edges`: produced edges currently hot in registers (cleared on opaque calls
      and legitimate frame exits).
    - `storage_frontier_edges`: produced edges that still have at least one unscheduled
      consumer (NOT cleared by opaque calls or frame exits).
    - `cut_epoch`: chunk-boundary counter bumped at every cut or legitimate frame exit.
    """

    __slots__ = (
        "_node_to_idx",
        "_idx_to_edge",
        "_node_outputs",
        "_node_consumed",
        "_is_opaque",
        "_consumer_marked",
        "_remaining_consumers",
        "_live_edges",
        "_storage_frontier_edges",
        "_cut_epoch",
    )

    def __init__(
        self,
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        execution_hints: Mapping[NodeId, ExecutionHints],
    ) -> None:
        all_nodes: set[NodeId] = (
            set(node_outputs.keys())
            | set(edge_consumers.keys())
            | set(execution_hints.keys())
        )
        node_to_idx: dict[NodeId, int] = {
            nid: idx for idx, nid in enumerate(all_nodes)
        }
        num_nodes = len(node_to_idx)
        is_opaque: list[bool] = [True] * num_nodes
        for nid, hints in execution_hints.items():
            if hints.execution_class is ExecutionClass.INLINE:
                is_opaque[node_to_idx[nid]] = False
        self._init_from_dense(node_to_idx, is_opaque, node_outputs, edge_consumers)

    @classmethod
    def from_indexed(
        cls,
        node_to_idx: dict[NodeId, int],
        exec_classes: list[ExecutionClass],
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        execution_hints: Mapping[NodeId, ExecutionHints],
    ) -> LiveVariableTracker:
        """Build a tracker sharing `SortContext`'s dense `0..N-1` node index."""
        tracker = cls.__new__(cls)
        is_opaque = [ec is ExecutionClass.OPAQUE_CALL for ec in exec_classes]
        tracker._init_from_dense(
            node_to_idx,
            is_opaque,
            node_outputs,
            edge_consumers,
            execution_hints=execution_hints,
            shared_node_map=True,
        )
        return tracker

    def _init_from_dense(
        self,
        node_to_idx: dict[NodeId, int],
        is_opaque: list[bool],
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        *,
        execution_hints: Mapping[NodeId, ExecutionHints] | None = None,
        shared_node_map: bool = False,
    ) -> None:
        num_nodes = len(is_opaque)
        consumer_marked: list[bool] = [False] * num_nodes
        node_outputs_arr: list[tuple[int, ...]] = [()] * num_nodes
        node_consumed_arr: list[tuple[int, ...]] = [()] * num_nodes

        edge_to_idx: dict[EdgeId, int] = {}
        idx_to_edge: list[EdgeId] = []
        remaining_consumers: list[int] = []

        get_node = node_to_idx.get
        get_edge = edge_to_idx.get

        def _ensure_node(nid: NodeId) -> int:
            nonlocal node_to_idx, get_node, shared_node_map
            if shared_node_map:
                node_to_idx = dict(node_to_idx)
                get_node = node_to_idx.get
                shared_node_map = False
            n_idx = len(is_opaque)
            node_to_idx[nid] = n_idx
            hints = execution_hints.get(nid) if execution_hints is not None else None
            is_opaque.append(
                hints is None or hints.execution_class is ExecutionClass.OPAQUE_CALL
            )
            consumer_marked.append(False)
            node_outputs_arr.append(())
            node_consumed_arr.append(())
            return n_idx

        for nid, ins_set in edge_consumers.items():
            if not ins_set:
                continue
            n_idx = get_node(nid)
            if n_idx is None:
                n_idx = _ensure_node(nid)
            consumed_list: list[int] = []
            for e in ins_set:
                e_idx = get_edge(e)
                if e_idx is None:
                    e_idx = len(idx_to_edge)
                    edge_to_idx[e] = e_idx
                    idx_to_edge.append(e)
                    remaining_consumers.append(1)
                else:
                    remaining_consumers[e_idx] += 1
                consumed_list.append(e_idx)
            node_consumed_arr[n_idx] = tuple(consumed_list)

        for nid, outs_set in node_outputs.items():
            if not outs_set:
                continue
            n_idx = get_node(nid)
            if n_idx is None:
                n_idx = _ensure_node(nid)
            out_list: list[int] = []
            for e in outs_set:
                e_idx = get_edge(e)
                if e_idx is not None:
                    # Only edges with at least one consumer can ever enter live/frontier.
                    out_list.append(e_idx)
            if out_list:
                node_outputs_arr[n_idx] = tuple(out_list)

        self._node_to_idx = node_to_idx
        self._is_opaque = is_opaque
        self._consumer_marked = consumer_marked
        self._idx_to_edge = idx_to_edge
        self._node_outputs = node_outputs_arr
        self._node_consumed = node_consumed_arr
        self._remaining_consumers = remaining_consumers
        self._live_edges: set[int] = set()
        self._storage_frontier_edges: set[int] = set()
        self._cut_epoch: int = 0

    def mark_idx_scheduled(self, node_idx: int) -> None:
        """Fast path updating live/frontier state directly from dense `node_idx`."""
        consumed = self._node_consumed[node_idx]
        outputs = self._node_outputs[node_idx]
        remaining = self._remaining_consumers
        live = self._live_edges
        frontier = self._storage_frontier_edges

        # FIRST: record this node as a scheduled consumer (idempotent per node).
        if consumed and not self._consumer_marked[node_idx]:
            self._consumer_marked[node_idx] = True
            for e_idx in consumed:
                remaining[e_idx] -= 1

        # SECOND: mark outputs live only while unscheduled consumers still remain.
        # Sole-consumer self-consumed edges already reached remaining == 0 in FIRST,
        # and re-marking a producer after its last consumer will not resurrect an
        # exhausted edge.
        if outputs:
            for e_idx in outputs:
                if remaining[e_idx] > 0:
                    live.add(e_idx)
                    frontier.add(e_idx)

        # THIRD: retire consumed edges whose last consumer has now run.
        if consumed:
            for e_idx in consumed:
                if remaining[e_idx] == 0:
                    live.discard(e_idx)
                    frontier.discard(e_idx)

        # FOURTH: opaque calls clobber register-live state (not storage frontier).
        if self._is_opaque[node_idx]:
            live.clear()

    def mark_node_scheduled(self, node_id: NodeId) -> None:
        """Update live and storage-frontier state after scheduling `node_id`."""
        node_idx = self._node_to_idx.get(node_id)
        if node_idx is None:
            # Unhinted / unmentioned node defaults conservatively to OPAQUE_CALL.
            self._live_edges.clear()
            return
        self.mark_idx_scheduled(node_idx)

    def clear_all(self) -> None:
        """Clear register-live state (preserving storage frontier and consumer counts)."""
        self._live_edges.clear()

    def notify_cut(self) -> None:
        """Advance the chunk-boundary epoch counter (additive scheduler signal only)."""
        self._cut_epoch += 1

    def cut_epoch(self) -> int:
        """Return the number of chunk boundaries seen so far."""
        return self._cut_epoch

    def count_live(self) -> int:
        """Return the number of currently register-live edges."""
        return len(self._live_edges)

    def count_storage_frontier(self) -> int:
        """Return the number of produced edges still awaiting unscheduled consumers."""
        return len(self._storage_frontier_edges)

    def consumes_live(self, node_id: NodeId) -> bool:
        """Return whether `node_id` consumes any currently register-live edge."""
        live = self._live_edges
        if not live:
            return False
        node_idx = self._node_to_idx.get(node_id)
        if node_idx is None:
            return False
        return not live.isdisjoint(self._node_consumed[node_idx])

    def is_retiring_or_consumes_live(self, node_id: NodeId) -> bool:
        """Fast combined check: consumes any live edge OR retires any frontier edge."""
        node_idx = self._node_to_idx.get(node_id)
        if node_idx is None:
            return False
        consumed = self._node_consumed[node_idx]
        if not consumed:
            return False
        live = self._live_edges
        if live and not live.isdisjoint(consumed):
            return True
        if not self._consumer_marked[node_idx]:
            frontier = self._storage_frontier_edges
            if frontier:
                remaining = self._remaining_consumers
                for e_idx in consumed:
                    if remaining[e_idx] == 1 and e_idx in frontier:
                        return True
        return False

    def storage_delta(self, node_id: NodeId) -> tuple[int, int]:
        """Return `(created, retired)` storage-frontier counts if `node_id` runs next."""
        node_idx = self._node_to_idx.get(node_id)
        if node_idx is None:
            return (0, 0)

        frontier = self._storage_frontier_edges
        remaining = self._remaining_consumers
        consumed = self._node_consumed[node_idx]
        unmarked_consumer = not self._consumer_marked[node_idx]

        created = 0
        for e_idx in self._node_outputs[node_idx]:
            if remaining[e_idx] <= 0 or e_idx in frontier:
                continue
            if unmarked_consumer and remaining[e_idx] == 1 and e_idx in consumed:
                continue
            created += 1

        retired = 0
        if unmarked_consumer:
            for e_idx in consumed:
                if remaining[e_idx] == 1 and e_idx in frontier:
                    retired += 1

        return (created, retired)

    def compute_delta_idx(self, node_idx: int) -> int:
        """Fast path predicting register-live delta directly from dense `node_idx`."""
        live = self._live_edges
        if self._is_opaque[node_idx]:
            return -len(live)

        remaining = self._remaining_consumers
        consumed = self._node_consumed[node_idx]
        unmarked_consumer = not self._consumer_marked[node_idx]
        delta = 0
        for e_idx in self._node_outputs[node_idx]:
            if remaining[e_idx] <= 0 or e_idx in live:
                continue
            if unmarked_consumer and remaining[e_idx] == 1 and e_idx in consumed:
                continue
            delta += 1

        if unmarked_consumer:
            for e_idx in consumed:
                if remaining[e_idx] == 1 and e_idx in live:
                    delta -= 1

        return delta

    def compute_delta(self, node_id: NodeId) -> int:
        """Predict the change in register-live count if `node_id` runs next."""
        node_idx = self._node_to_idx.get(node_id)
        if node_idx is None:
            return -len(self._live_edges)
        return self.compute_delta_idx(node_idx)

    def live_edges(self) -> frozenset[EdgeId]:
        """Return currently register-live `EdgeId`s (for diagnostics/testing)."""
        return frozenset(self._idx_to_edge[e_idx] for e_idx in self._live_edges)
