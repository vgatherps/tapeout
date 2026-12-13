"""Event-frame tree, canonical path trie, and closed-path eligibility index."""

from __future__ import annotations

import heapq


class _UniqueMinHeap:
    """Min-heap with O(1) membership deduplication for dense integer IDs."""

    def __init__(self) -> None:
        self._heap: list[int] = []
        self._present: set[int] = set()

    def push(self, item: int) -> None:
        if item not in self._present:
            self._present.add(item)
            heapq.heappush(self._heap, item)

    def pop(self) -> int:
        item = heapq.heappop(self._heap)
        self._present.remove(item)
        return item

    def peek(self) -> int:
        return self._heap[0]

    def clear(self) -> None:
        self._heap.clear()
        self._present.clear()

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, item: int) -> bool:
        return item in self._present


class _OpenFrameQueryState:
    """Single active-frame cache of compatible closed producer paths.

    At most one `_OpenFrameQueryState` is retained globally in `_FramePathIndex`.
    Because a frame's open-event set is invariant across every return from child
    subframes, `match_memo` remains valid while that frame stays cached and bounds
    trie parent walks for that frame to O(touched trie nodes).
    """

    def __init__(self, cur_path_id: int, open_depth: int, log_cursor: int) -> None:
        self.compat_heap: list[tuple[int, int]] = []
        self.pushed_min: dict[int, int] = {}
        self.match_memo: dict[int, int] = {0: 0, cur_path_id: open_depth}
        self.log_cursor: int = log_cursor


class _FramePathIndex:
    """Tracks frame instances, canonical event paths, and enterable event queues.

    Rule 3 permits opening an internal event `E` inside an open frame `F` iff `E`'s
    producer ran in a frame whose event set is a superset of `F`'s open events.

    Producer frames fall into two regimes:
    - **Producer frame still open**: `E` can only be entered from that exact producer
      frame (never deeper), so `E` is indexed directly in `open_frame_ready[p_frame]`.
    - **Producer frame already closed**: `E` is indexed by its producer's canonical
      path ID in `active_closed_events_by_path`. At most one `_OpenFrameQueryState`
      is cached globally (with a memoized trie walk `match_memo` and a monotonic
      cursor into `closed_push_log`), keeping total retained heap entries strictly
      bounded by O(active events) rather than growing across suspended stack frames.
    """

    def __init__(
        self,
        num_events: int,
        external_flag: list[bool],
        producer_idx: list[int],
    ) -> None:
        self._external_flag = external_flag
        self._producer_idx = producer_idx

        # Per-frame instance state (index 0 is root, path_id 0 is root).
        # Physical ancestry and depth live solely in the interned path trie below.
        self._frame_is_open: list[bool] = [True]
        self._frame_path_id: list[int] = [0]

        # Canonical path trie: (parent_path_id, event_idx) -> path_id.
        self._path_trie: dict[tuple[int, int], int] = {}
        self._path_parent: list[int] = [-1]
        self._path_event: list[int] = [-1]
        self._path_depth: list[int] = [0]

        # Open event membership on the active frame stack and O(1) closed-presence flags.
        self._open_event_flags: list[bool] = [False] * num_events
        self._open_depth: int = 0
        self._event_ever_closed: list[bool] = [False] * num_events
        self._open_frame_has_closed_child: list[bool] = [False]

        # Ready handlers and enterable event queues.
        self.ready_handlers_by_event: list[list[int]] = [[] for _ in range(num_events)]
        self._event_in_active_index: list[bool] = [False] * num_events
        self._ready_external = _UniqueMinHeap()
        self._root_ready_internal = _UniqueMinHeap()
        self._held_plain_events = _UniqueMinHeap()
        self._open_frame_ready: dict[int, _UniqueMinHeap] = {}

        # Active-only closed-producer paths (spent paths deactivate in O(1)).
        self._active_closed_events_by_path: dict[int, _UniqueMinHeap] = {}
        self._active_closed_path_of_event: list[int] = [-1] * num_events
        self._path_active_count: dict[int, int] = {}
        self._active_closed_paths_by_depth: dict[int, set[int]] = {}
        self._closed_push_log: list[int] = []

        # Single globally cached compatibility query state (never retained per stack frame).
        self._cached_query_frame: int = -1
        self._cached_query: _OpenFrameQueryState | None = None

        # Instrumentation counters for scaling tests.
        self.eligibility_checks: int = 0
        self.frame_parent_visits: int = 0

    def add_ready_handler(
        self,
        ev_idx: int,
        node_idx: int,
        call_frame: list[int],
        triggered: list[bool],
    ) -> None:
        """Record a ready handler for `ev_idx` and index `ev_idx` if enterable."""
        self.ready_handlers_by_event[ev_idx].append(node_idx)
        if self._external_flag[ev_idx]:
            if not self._event_in_active_index[ev_idx]:
                self._event_in_active_index[ev_idx] = True
                self._ready_external.push(ev_idx)
        else:
            self.activate_internal_event(ev_idx, call_frame, triggered)

    def mark_held_plain_event(self, ev_idx: int) -> None:
        """Record that non-root event `ev_idx` has held plain calls waiting for a frame."""
        if ev_idx >= 0:
            self._held_plain_events.push(ev_idx)

    def activate_internal_event(
        self,
        ev_idx: int,
        call_frame: list[int],
        triggered: list[bool],
    ) -> None:
        """Index a ready, triggered, producer-scheduled internal event."""
        if self._event_in_active_index[ev_idx]:
            return
        prod_idx = self._producer_idx[ev_idx]
        p_frame = call_frame[prod_idx]
        if p_frame == -1 or not triggered[ev_idx]:
            return
        if not self.ready_handlers_by_event[ev_idx]:
            return

        self._event_in_active_index[ev_idx] = True
        if p_frame == 0:
            self._root_ready_internal.push(ev_idx)
            return

        if self._frame_is_open[p_frame]:
            heap = self._open_frame_ready.get(p_frame)
            if heap is None:
                heap = _UniqueMinHeap()
                self._open_frame_ready[p_frame] = heap
            heap.push(ev_idx)
            return

        # Producer's frame already closed: enterable from root or any compatible frame.
        self._root_ready_internal.push(ev_idx)
        p_path_id = self._frame_path_id[p_frame]
        self._active_closed_path_of_event[ev_idx] = p_path_id

        prev_count = self._path_active_count.get(p_path_id, 0)
        self._path_active_count[p_path_id] = prev_count + 1
        if prev_count == 0:
            depth = self._path_depth[p_path_id]
            self._active_closed_paths_by_depth.setdefault(depth, set()).add(p_path_id)

        path_heap = self._active_closed_events_by_path.get(p_path_id)
        if path_heap is None:
            path_heap = _UniqueMinHeap()
            self._active_closed_events_by_path[p_path_id] = path_heap
            path_heap.push(ev_idx)
            self._closed_push_log.append(p_path_id)
        else:
            self._clean_closed_path_top(path_heap)
            prev_min = path_heap.peek() if path_heap else -1
            path_heap.push(ev_idx)
            if prev_min == -1 or ev_idx < prev_min:
                self._closed_push_log.append(p_path_id)

    def pull_handlers(self, ev_idx: int) -> list[int]:
        """Take all queued ready handlers for `ev_idx` and deactivate `ev_idx`."""
        handlers = self.ready_handlers_by_event[ev_idx]
        if not handlers:
            return []
        self.ready_handlers_by_event[ev_idx] = []
        self._event_in_active_index[ev_idx] = False

        p_path_id = self._active_closed_path_of_event[ev_idx]
        if p_path_id != -1:
            self._active_closed_path_of_event[ev_idx] = -1
            new_count = self._path_active_count[p_path_id] - 1
            if new_count == 0:
                del self._path_active_count[p_path_id]
                depth = self._path_depth[p_path_id]
                bucket = self._active_closed_paths_by_depth[depth]
                bucket.discard(p_path_id)
                if not bucket:
                    del self._active_closed_paths_by_depth[depth]
                self._active_closed_events_by_path.pop(p_path_id, None)
            else:
                self._path_active_count[p_path_id] = new_count
        return handlers

    def enter_frame(self, parent_frame_idx: int, ev_idx: int) -> int:
        """Open a new frame instance for `ev_idx` under `parent_frame_idx`."""
        new_frame_idx = len(self._frame_is_open)
        self._frame_is_open.append(True)

        parent_path_id = self._frame_path_id[parent_frame_idx]
        trie_key = (parent_path_id, ev_idx)
        child_path_id = self._path_trie.get(trie_key)
        if child_path_id is None:
            child_path_id = len(self._path_depth)
            self._path_trie[trie_key] = child_path_id
            self._path_parent.append(parent_path_id)
            self._path_event.append(ev_idx)
            self._path_depth.append(self._path_depth[parent_path_id] + 1)
        self._frame_path_id.append(child_path_id)

        self._open_event_flags[ev_idx] = True
        self._open_depth += 1
        self._open_frame_has_closed_child.append(False)
        return new_frame_idx

    def exit_frame(self, frame_idx: int, ev_idx: int) -> None:
        """Close `frame_idx`, discarding its open-frame heap and cached query if owned."""
        self._frame_is_open[frame_idx] = False
        self._open_frame_ready.pop(frame_idx, None)
        if self._cached_query_frame == frame_idx:
            self._cached_query_frame = -1
            self._cached_query = None
        if ev_idx >= 0:
            self._event_ever_closed[ev_idx] = True
            self._open_frame_has_closed_child.pop()
            self._open_frame_has_closed_child[-1] = True
            self._open_event_flags[ev_idx] = False
            self._open_depth -= 1
            if self._open_depth == 0:
                self._closed_push_log.clear()

    def find_next_event(
        self,
        current_frame_idx: int,
        held_plain_calls: dict[int, list[int]],
    ) -> int:
        """Return the smallest enterable `event_idx` for `current_frame_idx`, or `-1`."""
        if current_frame_idx == 0:
            return self._find_next_root_event(held_plain_calls)
        return self._find_next_nested_event(current_frame_idx)

    def retained_internal_heap_entries(self) -> int:
        """Return total entries currently retained across all internal event heaps."""
        cached_entries = (
            len(self._cached_query.compat_heap) if self._cached_query is not None else 0
        )
        return (
            len(self._root_ready_internal)
            + sum(len(h) for h in self._open_frame_ready.values())
            + sum(len(h) for h in self._active_closed_events_by_path.values())
            + cached_entries
        )

    def count_event_heap_entries(self, ev_idx: int) -> int:
        """Return how many internal heap entries currently reference `ev_idx`."""
        count = 1 if ev_idx in self._root_ready_internal else 0
        count += sum(1 for h in self._open_frame_ready.values() if ev_idx in h)
        count += sum(1 for h in self._active_closed_events_by_path.values() if ev_idx in h)
        if self._cached_query is not None:
            count += sum(1 for e, _ in self._cached_query.compat_heap if e == ev_idx)
        return count

    # ===== Internal lookup helpers =====

    def _is_active_event(self, ev_idx: int) -> bool:
        return self._event_in_active_index[ev_idx] and bool(self.ready_handlers_by_event[ev_idx])

    def _clean_closed_path_top(self, path_heap: _UniqueMinHeap) -> None:
        while path_heap and not self._is_active_event(path_heap.peek()):
            path_heap.pop()

    def _find_next_root_event(self, held_plain_calls: dict[int, list[int]]) -> int:
        # 1. External events first (only enterable at root).
        while self._ready_external:
            ev_idx = self._ready_external.pop()
            if self._is_active_event(ev_idx):
                return ev_idx

        # 2. Internal events (every active internal event is enterable at root).
        while self._root_ready_internal:
            ev_idx = self._root_ready_internal.pop()
            if self._is_active_event(ev_idx):
                return ev_idx

        # 3. Held plain calls needing a frame opened at root.
        while self._held_plain_events:
            ev_idx = self._held_plain_events.pop()
            if held_plain_calls.get(ev_idx):
                return ev_idx

        return -1

    def _is_path_compatible(
        self,
        p_path_id: int,
        cur_path_id: int,
        open_depth: int,
        memo: dict[int, int],
    ) -> bool:
        if p_path_id == cur_path_id or self._path_parent[p_path_id] == cur_path_id:
            memo[p_path_id] = open_depth
            return True
        cached = memo.get(p_path_id)
        if cached is not None:
            return cached == open_depth
        self.eligibility_checks += 1
        if self._path_depth[p_path_id] < open_depth:
            return False

        trail: list[int] = []
        curr = p_path_id
        path_parent = self._path_parent
        while curr not in memo:
            self.frame_parent_visits += 1
            trail.append(curr)
            curr = path_parent[curr]

        acc = memo[curr]
        path_event = self._path_event
        open_flags = self._open_event_flags
        for node in reversed(trail):
            if open_flags[path_event[node]]:
                acc += 1
            memo[node] = acc
        return acc == open_depth

    def _offer_path_to_query_state(
        self,
        state: _OpenFrameQueryState,
        p_path_id: int,
        cur_path_id: int,
        open_depth: int,
    ) -> None:
        path_heap = self._active_closed_events_by_path.get(p_path_id)
        if path_heap is None:
            return
        self._clean_closed_path_top(path_heap)
        if not path_heap:
            return
        if not self._is_path_compatible(p_path_id, cur_path_id, open_depth, state.match_memo):
            return
        min_ev = path_heap.peek()
        prev_pushed = state.pushed_min.get(p_path_id)
        if prev_pushed is None or min_ev < prev_pushed:
            state.pushed_min[p_path_id] = min_ev
            heapq.heappush(state.compat_heap, (min_ev, p_path_id))

    def _get_or_update_query_state(
        self,
        current_frame_idx: int,
    ) -> _OpenFrameQueryState | None:
        if not self._active_closed_paths_by_depth:
            return None
        cur_path_id = self._frame_path_id[current_frame_idx]
        cur_ev = self._path_event[cur_path_id]
        if not self._event_ever_closed[cur_ev] and not self._open_frame_has_closed_child[-1]:
            return None

        open_depth = self._open_depth
        if self._cached_query_frame == current_frame_idx and self._cached_query is not None:
            state = self._cached_query
            log = self._closed_push_log
            if state.log_cursor < len(log):
                for idx in range(state.log_cursor, len(log)):
                    self._offer_path_to_query_state(state, log[idx], cur_path_id, open_depth)
                state.log_cursor = len(log)
            return state

        state = _OpenFrameQueryState(
            cur_path_id=cur_path_id,
            open_depth=open_depth,
            log_cursor=len(self._closed_push_log),
        )
        for depth, path_set in self._active_closed_paths_by_depth.items():
            if depth < open_depth:
                continue
            if depth == 1:
                # With depth == 1 >= open_depth >= 1, only cur_path_id can match.
                if cur_path_id in path_set:
                    self._offer_path_to_query_state(state, cur_path_id, cur_path_id, open_depth)
                continue
            for p_path_id in path_set:
                self._offer_path_to_query_state(state, p_path_id, cur_path_id, open_depth)

        if not state.compat_heap:
            return None

        self._cached_query_frame = current_frame_idx
        self._cached_query = state
        return state

    def _peek_compatible_closed_event(
        self,
        state: _OpenFrameQueryState,
    ) -> tuple[int, int] | None:
        compat_heap = state.compat_heap
        pushed_min = state.pushed_min
        open_flags = self._open_event_flags

        while compat_heap:
            ev_idx, p_path_id = compat_heap[0]
            path_heap = self._active_closed_events_by_path.get(p_path_id)
            if path_heap is None:
                heapq.heappop(compat_heap)
                if pushed_min.get(p_path_id) == ev_idx:
                    del pushed_min[p_path_id]
                continue

            self._clean_closed_path_top(path_heap)
            if not path_heap:
                heapq.heappop(compat_heap)
                if pushed_min.get(p_path_id) == ev_idx:
                    del pushed_min[p_path_id]
                continue

            cur_min = path_heap.peek()
            if cur_min == ev_idx and not open_flags[ev_idx]:
                return (ev_idx, p_path_id)

            # Stale heap entry: drop it and re-seed with the path's current minimum.
            heapq.heappop(compat_heap)
            if pushed_min.get(p_path_id) == ev_idx:
                del pushed_min[p_path_id]
            if cur_min != ev_idx:
                prev_pushed = pushed_min.get(p_path_id)
                if prev_pushed is None or cur_min < prev_pushed:
                    pushed_min[p_path_id] = cur_min
                    heapq.heappush(compat_heap, (cur_min, p_path_id))
        return None

    def _find_next_nested_event(self, current_frame_idx: int) -> int:
        open_flags = self._open_event_flags

        open_heap = self._open_frame_ready.get(current_frame_idx)
        cand_open = -1
        if open_heap is not None:
            while open_heap:
                ev_idx = open_heap.peek()
                if self._is_active_event(ev_idx) and not open_flags[ev_idx]:
                    cand_open = ev_idx
                    break
                open_heap.pop()

        state = self._get_or_update_query_state(current_frame_idx)
        compat_cand = self._peek_compatible_closed_event(state) if state is not None else None
        cand_compat = compat_cand[0] if compat_cand is not None else -1

        if cand_open == -1 and cand_compat == -1:
            return -1
        if cand_compat == -1 or (cand_open != -1 and cand_open <= cand_compat):
            assert open_heap is not None
            open_heap.pop()
            return cand_open

        assert state is not None and compat_cand is not None
        ev_idx, p_path_id = compat_cand
        heapq.heappop(state.compat_heap)
        if state.pushed_min.get(p_path_id) == ev_idx:
            del state.pushed_min[p_path_id]
        path_heap = self._active_closed_events_by_path.get(p_path_id)
        if path_heap is not None:
            if path_heap and path_heap.peek() == ev_idx:
                path_heap.pop()
            self._clean_closed_path_top(path_heap)
            if path_heap:
                nxt_min = path_heap.peek()
                prev_pushed = state.pushed_min.get(p_path_id)
                if prev_pushed is None or nxt_min < prev_pushed:
                    state.pushed_min[p_path_id] = nxt_min
                    heapq.heappush(state.compat_heap, (nxt_min, p_path_id))
        return ev_idx
