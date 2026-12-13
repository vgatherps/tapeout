"""Refcounted live-variable and storage-frontier tracker with single-writer edges."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet

from tapeout.sort.types import EdgeId, ExecutionClass, ExecutionHints, NodeId


class LiveVariableTracker:
    """Tracks register-live edges and storage-frontier edges during scheduling.

    Each `EdgeId` may be produced by at most one `NodeId` (matching Breadboard's
    `(call, port)` edge keying). Under this single-writer contract, total edge-incidence
    maintenance work across an entire sort is unconditionally linear `O(V + sum deg(e))`.

    Query complexity separation:
    - Candidate-loop predicates (`count_live`, `count_storage_frontier`, `consumes_live`,
      `is_retiring_or_consumes_live`) execute in strictly **O(1)** time with zero edge
      scans using incremental per-node counters (`_live_input_count`, `_retiring_frontier`).
    - Per-selected-node delta queries (`compute_delta`, `storage_delta`) read retired
      counts in O(1) from `_retiring_live` / `_retiring_frontier` and compute created
      counts directly over the node's own outputs in `O(out_degree(node))`.

    Invariants:
    - `live_edges`: produced edges currently hot in registers (cleared on opaque calls,
      `CutContinuation` boundaries, and legitimate frame exits).
    - `storage_frontier_edges`: produced edges that still have at least one unscheduled
      consumer (NEVER cleared by opaque calls, cuts, or frame exits).
    - `remaining_xor[e]`: bitwise XOR of all unscheduled consumer indices of edge `e`;
      when `remaining[e] == 1`, `remaining_xor[e]` directly yields the sole remaining
      consumer in O(1).
    """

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
        node_to_idx: dict[NodeId, int] = {nid: idx for idx, nid in enumerate(all_nodes)}
        num_nodes = len(node_to_idx)

        is_opaque: list[bool] = [True] * num_nodes
        for nid, hints in execution_hints.items():
            if hints.execution_class is ExecutionClass.INLINE:
                is_opaque[node_to_idx[nid]] = False

        edge_to_idx: dict[EdgeId, int] = {}
        idx_to_edge: list[EdgeId] = []
        edge_consumers_lists: list[list[int]] = []
        remaining: list[int] = []
        remaining_xor: list[int] = []
        node_consumed: list[tuple[int, ...]] = [()] * num_nodes

        for nid, ins in edge_consumers.items():
            if not ins:
                continue
            n_idx = node_to_idx[nid]
            consumed_ids: list[int] = []
            for ed in ins:
                e_idx = edge_to_idx.get(ed)
                if e_idx is None:
                    e_idx = len(idx_to_edge)
                    edge_to_idx[ed] = e_idx
                    idx_to_edge.append(ed)
                    edge_consumers_lists.append([n_idx])
                    remaining.append(1)
                    remaining_xor.append(n_idx)
                else:
                    edge_consumers_lists[e_idx].append(n_idx)
                    remaining[e_idx] += 1
                    remaining_xor[e_idx] ^= n_idx
                consumed_ids.append(e_idx)
            node_consumed[n_idx] = tuple(consumed_ids)

        num_edges = len(idx_to_edge)
        node_outputs_arr: list[tuple[tuple[int, bool], ...]] = [()] * num_nodes
        seen_producer: dict[EdgeId, NodeId] = {}

        for nid, outs in node_outputs.items():
            if not outs:
                continue
            n_idx = node_to_idx[nid]
            consumed_set = set(node_consumed[n_idx]) if node_consumed[n_idx] else set()
            out_entries: list[tuple[int, bool]] = []
            for ed in outs:
                prev_prod = seen_producer.get(ed)
                if prev_prod is not None and prev_prod != nid:
                    raise ValueError(
                        f"Edge {ed} has multiple producers: {prev_prod} and {nid}"
                    )
                seen_producer[ed] = nid
                e_idx = edge_to_idx.get(ed)
                if e_idx is None:
                    # Only edges with at least one consumer can ever enter live/frontier.
                    continue
                out_entries.append((e_idx, e_idx in consumed_set))
            if out_entries:
                node_outputs_arr[n_idx] = tuple(out_entries)

        self._node_to_idx = node_to_idx
        self._is_opaque = is_opaque
        self._consumer_marked: list[bool] = [False] * num_nodes
        self._idx_to_edge = idx_to_edge
        self._node_outputs = node_outputs_arr
        self._node_consumed = node_consumed
        self._edge_consumers: list[tuple[int, ...]] = [
            tuple(cs) for cs in edge_consumers_lists
        ]
        self._remaining = remaining
        self._remaining_xor = remaining_xor
        self._in_live: list[bool] = [False] * num_edges
        self._in_frontier: list[bool] = [False] * num_edges
        self._live_edges: set[int] = set()
        self._storage_frontier_edges: set[int] = set()

        # O(1) incremental per-node counters.
        self._live_input_count: list[int] = [0] * num_nodes
        self._retiring_frontier: list[int] = [0] * num_nodes
        self._retiring_live: list[int] = [0] * num_nodes

        self._cut_epoch: int = 0
        # Diagnostic counter of every edge-incidence touch in maintenance paths.
        self._maintenance_edge_ops: int = 0

    def mark_node_scheduled(self, node_id: NodeId) -> None:
        """Update live and storage-frontier state after scheduling `node_id`."""
        n_idx = self._node_to_idx.get(node_id)
        if n_idx is None:
            # Unhinted / unmentioned node defaults conservatively to OPAQUE_CALL.
            self.clear_all()
            return

        consumed = self._node_consumed[n_idx]
        remaining = self._remaining
        remaining_xor = self._remaining_xor
        in_live = self._in_live
        in_frontier = self._in_frontier
        consumer_marked = self._consumer_marked

        # 1. Record this node as a scheduled consumer (idempotent per node).
        if consumed and not consumer_marked[n_idx]:
            consumer_marked[n_idx] = True
            self._maintenance_edge_ops += len(consumed)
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
                    if in_live[e_idx]:
                        self._retiring_live[sole_c] += 1

        # 2. Mark outputs live/frontier while unscheduled consumers still remain.
        outputs = self._node_outputs[n_idx]
        if outputs:
            self._maintenance_edge_ops += len(outputs)
            for e_idx, _ in outputs:
                rem = remaining[e_idx]
                if rem <= 0:
                    continue
                if not in_frontier[e_idx]:
                    in_frontier[e_idx] = True
                    self._storage_frontier_edges.add(e_idx)
                    if rem == 1:
                        self._retiring_frontier[remaining_xor[e_idx]] += 1
                if not in_live[e_idx]:
                    in_live[e_idx] = True
                    self._live_edges.add(e_idx)
                    consumers = self._edge_consumers[e_idx]
                    self._maintenance_edge_ops += len(consumers)
                    for c_idx in consumers:
                        self._live_input_count[c_idx] += 1
                    if rem == 1:
                        self._retiring_live[remaining_xor[e_idx]] += 1

        # 3. Retire consumed edges whose last consumer has now run.
        if consumed:
            self._maintenance_edge_ops += len(consumed)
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

        # 4. Opaque calls clobber register-live state (not storage frontier).
        if self._is_opaque[n_idx]:
            self.clear_all()

    def clear_all(self) -> None:
        """Clear register-live state (preserving storage frontier and consumer counts)."""
        if not self._live_edges:
            return
        for e_idx in self._live_edges:
            self._in_live[e_idx] = False
            consumers = self._edge_consumers[e_idx]
            self._maintenance_edge_ops += 1 + len(consumers)
            for c_idx in consumers:
                self._live_input_count[c_idx] -= 1
            if self._remaining[e_idx] == 1:
                self._retiring_live[self._remaining_xor[e_idx]] -= 1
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
        """Return whether `node_id` consumes any currently register-live edge (O(1))."""
        idx = self._node_to_idx.get(node_id)
        return idx is not None and self._live_input_count[idx] > 0

    def is_retiring_or_consumes_live(self, node_id: NodeId) -> bool:
        """Return whether `node_id` consumes any live edge or retires a frontier edge (O(1))."""
        idx = self._node_to_idx.get(node_id)
        if idx is None:
            return False
        return self._live_input_count[idx] > 0 or self._retiring_frontier[idx] > 0

    def storage_delta(self, node_id: NodeId) -> tuple[int, int]:
        """Return `(created, retired)` storage-frontier counts if `node_id` runs next.

        Computes `created` over `node_id`'s own outputs (`O(out_degree(node_id))`) and
        reads `retired` in O(1) from `_retiring_frontier`.
        """
        idx = self._node_to_idx.get(node_id)
        if idx is None:
            return (0, 0)
        created = 0
        outputs = self._node_outputs[idx]
        if outputs:
            in_frontier = self._in_frontier
            remaining = self._remaining
            marked = self._consumer_marked[idx]
            for e_idx, is_self in outputs:
                if in_frontier[e_idx]:
                    continue
                rem = remaining[e_idx]
                if is_self and not marked:
                    rem -= 1
                if rem > 0:
                    created += 1
        return (created, self._retiring_frontier[idx])

    def compute_delta(self, node_id: NodeId) -> int:
        """Predict the change in register-live count if `node_id` runs next.

        Computes `created` over `node_id`'s own outputs (`O(out_degree(node_id))`) and
        reads `retired` in O(1) from `_retiring_live`.
        """
        idx = self._node_to_idx.get(node_id)
        if idx is None or self._is_opaque[idx]:
            return -len(self._live_edges)
        created = 0
        outputs = self._node_outputs[idx]
        if outputs:
            in_live = self._in_live
            remaining = self._remaining
            marked = self._consumer_marked[idx]
            for e_idx, is_self in outputs:
                if in_live[e_idx]:
                    continue
                rem = remaining[e_idx]
                if is_self and not marked:
                    rem -= 1
                if rem > 0:
                    created += 1
        return created - self._retiring_live[idx]

    def live_edges(self) -> frozenset[EdgeId]:
        """Return currently register-live `EdgeId`s (for diagnostics/testing)."""
        return frozenset(self._idx_to_edge[e_idx] for e_idx in self._live_edges)
