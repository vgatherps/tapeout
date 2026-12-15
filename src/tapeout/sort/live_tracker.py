"""Refcounted O(1) live-variable and storage-frontier tracker for topological sorting."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from tapeout.sort.types import EdgeId, ExecutionClass, ExecutionHints, NodeId


class LiveVariableTracker:
    """Tracks register-live edges and persistent storage-frontier edges in O(1).

    Invariants:
    - `live_edges`: produced edges currently hot in registers (cleared on opaque calls,
      `CutContinuation` boundaries, and legitimate frame exits).
    - `storage_frontier_edges`: produced edges with at least one unscheduled consumer
      (never cleared by opaque calls, cuts, or frame exits).
    - `remaining_xor[e]`: bitwise XOR of all unscheduled consumer indices of edge `e`.
      When `remaining[e] == 1`, `remaining_xor[e]` directly gives the sole remaining
      consumer in O(1), regardless of the edge's original fan-out.
    - `_dirty_nodes`: consumer indices whose `retiring_live` or `retiring_frontier`
      count changed since the last `drain_dirty_nodes()` call.
    """

    def __init__(
        self,
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        execution_hints: Mapping[NodeId, ExecutionHints],
    ) -> None:
        # 1. Assign dense 0..N-1 indices to all referenced nodes and classify inline/opaque.
        all_nodes = sorted(set(node_outputs) | set(edge_consumers) | set(execution_hints))
        self._idx_to_node: list[NodeId] = all_nodes
        self._node_to_idx: dict[NodeId, int] = {
            nid: idx for idx, nid in enumerate(self._idx_to_node)
        }
        num_nodes = len(self._idx_to_node)

        self._is_opaque: list[bool] = [True] * num_nodes
        for nid, hints in execution_hints.items():
            if hints.execution_class is ExecutionClass.INLINE:
                self._is_opaque[self._node_to_idx[nid]] = False

        # 2. Index consumed edges, initial consumer refcounts, and XOR consumer sets.
        edge_to_idx = self._init_consumer_tables(edge_consumers, num_nodes)
        num_edges = len(self._idx_to_edge)

        # 3. Index per-node output edges (skipping outputs with zero consumers).
        self._init_output_tables(node_outputs, edge_to_idx, num_nodes, num_edges)

        # 4. Initialize live/frontier sets and O(1) per-node incremental counters.
        self._consumer_marked: list[bool] = [False] * num_nodes
        self._in_live: list[bool] = [False] * num_edges
        self._in_frontier: list[bool] = [False] * num_edges
        self._live_edges: set[int] = set()
        self._storage_frontier_edges: set[int] = set()

        self._live_input_count: list[int] = [0] * num_nodes
        self._retiring_frontier: list[int] = [0] * num_nodes
        self._retiring_live: list[int] = [0] * num_nodes
        self._dirty_nodes: set[int] = set()

        self._cut_epoch: int = 0
        self._maintenance_edge_ops: int = 0

    def _init_consumer_tables(
        self,
        edge_consumers: Mapping[NodeId, AbstractSet[EdgeId]],
        num_nodes: int,
    ) -> dict[EdgeId, int]:
        edge_to_idx: dict[EdgeId, int] = {}
        idx_to_edge: list[EdgeId] = []
        consumers_lists: list[list[int]] = []
        remaining: list[int] = []
        remaining_xor: list[int] = []
        node_consumed: list[tuple[int, ...]] = [()] * num_nodes

        for nid, ins in edge_consumers.items():
            if not ins:
                continue
            n_idx = self._node_to_idx[nid]
            consumed_ids: list[int] = []
            for ed in ins:
                e_idx = edge_to_idx.get(ed)
                if e_idx is None:
                    e_idx = len(idx_to_edge)
                    edge_to_idx[ed] = e_idx
                    idx_to_edge.append(ed)
                    consumers_lists.append([n_idx])
                    remaining.append(1)
                    remaining_xor.append(n_idx)
                else:
                    consumers_lists[e_idx].append(n_idx)
                    remaining[e_idx] += 1
                    remaining_xor[e_idx] ^= n_idx
                consumed_ids.append(e_idx)
            node_consumed[n_idx] = tuple(consumed_ids)

        self._idx_to_edge = idx_to_edge
        self._node_consumed = node_consumed
        self._edge_consumers: list[tuple[int, ...]] = [tuple(cs) for cs in consumers_lists]
        self._remaining = remaining
        self._remaining_xor = remaining_xor
        return edge_to_idx

    def _init_output_tables(
        self,
        node_outputs: Mapping[NodeId, AbstractSet[EdgeId]],
        edge_to_idx: dict[EdgeId, int],
        num_nodes: int,
        num_edges: int,
    ) -> None:
        node_outputs_arr: list[tuple[tuple[int, bool], ...]] = [()] * num_nodes
        edge_producer: list[int] = [-1] * num_edges
        seen_producer: dict[EdgeId, NodeId] = {}

        for nid, outs in node_outputs.items():
            if not outs:
                continue
            n_idx = self._node_to_idx[nid]
            consumed_set = set(self._node_consumed[n_idx]) if self._node_consumed[n_idx] else set()
            out_entries: list[tuple[int, bool]] = []
            for ed in outs:
                prev_prod = seen_producer.get(ed)
                if prev_prod is not None and prev_prod != nid:
                    raise ValueError(f"Edge {ed} has multiple producers: {prev_prod} and {nid}")
                seen_producer[ed] = nid
                e_idx = edge_to_idx.get(ed)
                if e_idx is not None:
                    edge_producer[e_idx] = n_idx
                    out_entries.append((e_idx, e_idx in consumed_set))
            if out_entries:
                node_outputs_arr[n_idx] = tuple(out_entries)

        self._node_outputs = node_outputs_arr
        self._edge_producer = edge_producer

    # ===== State transitions =====

    def mark_node_scheduled(self, node_id: NodeId) -> None:
        """Update live and storage-frontier state after scheduling `node_id`."""
        n_idx = self._node_to_idx.get(node_id)
        if n_idx is None:
            # Unhinted/unmentioned nodes default conservatively to OPAQUE_CALL.
            self.clear_all()
            return

        self._record_consumer_scheduled(n_idx)
        self._activate_outputs(n_idx)
        self._retire_completed_inputs(n_idx)

        # Opaque calls clobber register-live state (storage frontier stays intact).
        if self._is_opaque[n_idx]:
            self.clear_all()

    def _record_consumer_scheduled(self, n_idx: int) -> None:
        consumed = self._node_consumed[n_idx]
        if not consumed or self._consumer_marked[n_idx]:
            return
        self._consumer_marked[n_idx] = True
        self._maintenance_edge_ops += len(consumed)

        remaining = self._remaining
        remaining_xor = self._remaining_xor
        in_live = self._in_live
        in_frontier = self._in_frontier
        dirty = self._dirty_nodes

        for e_idx in consumed:
            old_rem = remaining[e_idx]
            new_rem = old_rem - 1
            if old_rem == 1:
                if in_frontier[e_idx]:
                    self._retiring_frontier[n_idx] -= 1
                if in_live[e_idx]:
                    self._retiring_live[n_idx] -= 1
            remaining[e_idx] = new_rem
            remaining_xor[e_idx] ^= n_idx
            if new_rem == 1:
                sole_c = remaining_xor[e_idx]
                if in_frontier[e_idx]:
                    self._retiring_frontier[sole_c] += 1
                    dirty.add(sole_c)
                if in_live[e_idx]:
                    self._retiring_live[sole_c] += 1
                    dirty.add(sole_c)
                if sole_c == self._edge_producer[e_idx]:
                    dirty.add(sole_c)
            elif new_rem == 0:
                prod_idx = self._edge_producer[e_idx]
                if prod_idx != -1:
                    dirty.add(prod_idx)

    def _activate_outputs(self, n_idx: int) -> None:
        outputs = self._node_outputs[n_idx]
        if not outputs:
            return
        self._maintenance_edge_ops += len(outputs)

        remaining = self._remaining
        remaining_xor = self._remaining_xor
        in_live = self._in_live
        in_frontier = self._in_frontier
        dirty = self._dirty_nodes

        for e_idx, _ in outputs:
            rem = remaining[e_idx]
            if rem <= 0:
                continue
            if not in_frontier[e_idx]:
                in_frontier[e_idx] = True
                self._storage_frontier_edges.add(e_idx)
                if rem == 1:
                    sole_c = remaining_xor[e_idx]
                    self._retiring_frontier[sole_c] += 1
                    dirty.add(sole_c)
            if not in_live[e_idx]:
                in_live[e_idx] = True
                self._live_edges.add(e_idx)
                consumers = self._edge_consumers[e_idx]
                self._maintenance_edge_ops += len(consumers)
                for c_idx in consumers:
                    self._live_input_count[c_idx] += 1
                if rem == 1:
                    sole_c = remaining_xor[e_idx]
                    self._retiring_live[sole_c] += 1
                    dirty.add(sole_c)

    def _retire_completed_inputs(self, n_idx: int) -> None:
        consumed = self._node_consumed[n_idx]
        if not consumed:
            return
        self._maintenance_edge_ops += len(consumed)

        remaining = self._remaining
        in_live = self._in_live
        in_frontier = self._in_frontier

        for e_idx in consumed:
            if remaining[e_idx] != 0:
                continue
            if in_frontier[e_idx]:
                in_frontier[e_idx] = False
                self._storage_frontier_edges.discard(e_idx)
            if in_live[e_idx]:
                in_live[e_idx] = False
                self._live_edges.discard(e_idx)
                consumers = self._edge_consumers[e_idx]
                self._maintenance_edge_ops += len(consumers)
                for c_idx in consumers:
                    self._live_input_count[c_idx] -= 1

    def clear_all(self) -> None:
        """Clear register-live state (preserving storage frontier and consumer counts)."""
        if not self._live_edges:
            return
        dirty = self._dirty_nodes
        for e_idx in self._live_edges:
            self._in_live[e_idx] = False
            consumers = self._edge_consumers[e_idx]
            self._maintenance_edge_ops += 1 + len(consumers)
            for c_idx in consumers:
                self._live_input_count[c_idx] -= 1
            if self._remaining[e_idx] == 1:
                sole_c = self._remaining_xor[e_idx]
                self._retiring_live[sole_c] -= 1
                dirty.add(sole_c)
        self._live_edges.clear()

    def notify_cut(self) -> None:
        """Advance the chunk-boundary epoch counter."""
        self._cut_epoch += 1

    def drain_dirty_nodes(self) -> tuple[NodeId, ...]:
        """Return and clear nodes whose retiring live/frontier counts changed."""
        if not self._dirty_nodes:
            return ()
        idx_to_node = self._idx_to_node
        out = tuple(idx_to_node[idx] for idx in sorted(self._dirty_nodes))
        self._dirty_nodes.clear()
        return out

    # ===== O(1) / O(out_degree) Queries =====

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
        """Return whether `node_id` consumes any currently register-live edge (O(1))."""
        idx = self._node_to_idx.get(node_id)
        return idx is not None and self._live_input_count[idx] > 0

    def is_retiring_or_consumes_live(self, node_id: NodeId) -> bool:
        """Return whether `node_id` consumes any live edge or retires a frontier edge (O(1))."""
        idx = self._node_to_idx.get(node_id)
        if idx is None:
            return False
        return self._live_input_count[idx] > 0 or self._retiring_frontier[idx] > 0

    def _created_count(self, idx: int, active_flags: list[bool]) -> int:
        outputs = self._node_outputs[idx]
        if not outputs:
            return 0
        remaining = self._remaining
        marked = self._consumer_marked[idx]
        created = 0
        for e_idx, is_self in outputs:
            if active_flags[e_idx]:
                continue
            rem = remaining[e_idx]
            if is_self and not marked:
                rem -= 1
            if rem > 0:
                created += 1
        return created

    def storage_delta(self, node_id: NodeId) -> tuple[int, int]:
        """Return `(created, retired)` storage-frontier counts if `node_id` runs next."""
        idx = self._node_to_idx.get(node_id)
        if idx is None:
            return (0, 0)
        return (self._created_count(idx, self._in_frontier), self._retiring_frontier[idx])

    def storage_frontier_delta(self, node_id: NodeId) -> int:
        """Return net `created - retired` storage-frontier delta if `node_id` runs next."""
        created, retired = self.storage_delta(node_id)
        return created - retired

    def compute_delta(self, node_id: NodeId) -> int:
        """Predict the change in register-live count if `node_id` runs next."""
        idx = self._node_to_idx.get(node_id)
        if idx is None or self._is_opaque[idx]:
            return -len(self._live_edges)
        return self._created_count(idx, self._in_live) - self._retiring_live[idx]

    def live_edges(self) -> frozenset[EdgeId]:
        """Return currently register-live `EdgeId`s (for diagnostics/testing)."""
        return frozenset(self._idx_to_edge[e_idx] for e_idx in self._live_edges)
