"""Event-frame tree, canonical path trie, and closed-path eligibility index."""

from __future__ import annotations

from sortedcontainers import SortedDict, SortedSet


class _OpenFrameQueryState:
    """Single active-frame cache of compatible closed producer paths.

    At most one `_OpenFrameQueryState` is retained globally in `_FramePathIndex`.
    Because a frame's open-event set is invariant across returns from child
    subframes, `match_memo` stays valid while cached and bounds trie walks for
    that frame to O(touched trie nodes).
    """

    __slots__ = ("compat_events", "compat_min_by_path", "match_memo", "log_cursor")

    def __init__(self, cur_path_id: int, open_depth: int, log_cursor: int) -> None:
        self.compat_events: SortedSet[tuple[int, int]] = SortedSet()
        self.compat_min_by_path: dict[int, int] = {}
        self.match_memo: dict[int, int] = {0: 0, cur_path_id: open_depth}
        self.log_cursor: int = log_cursor


class _FramePathIndex:
    """Tracks frame instances, canonical event paths, and enterable event queues.

    Rule 3 permits opening an internal event `E` inside an open frame `F` iff `E`'s
    producer ran in a frame whose event set is a superset of `F`'s open events:

    - **Producer frame still open**: `E` can only open directly inside that frame,
      so it lives in `_open_frame_ready[p_frame]`.
    - **Producer frame already closed**: `E` can open at root or inside any open
      frame whose event set is a subset of the producer's canonical path, so it is
      indexed under `_active_closed_events_by_path[p_path_id]`.

    All event sets use `sortedcontainers.SortedSet` for O(log n) eager removal on
    `pull_handlers`, eliminating stale-entry sweeps.
    """

    def __init__(
        self,
        num_events: int,
        external_flag: list[bool],
        producer_idx: list[int],
    ) -> None:
        self._external_flag = external_flag
        self._producer_idx = producer_idx

        # Per-frame instance state (frame 0 and path 0 are root).
        self._frame_is_open: list[bool] = [True]
        self._frame_path_id: list[int] = [0]

        # Canonical path trie: (parent_path_id, event_idx) -> path_id.
        self._path_trie: dict[tuple[int, int], int] = {}
        self._path_parent: list[int] = [-1]
        self._path_event: list[int] = [-1]
        self._path_depth: list[int] = [0]

        # Active open-frame stack membership and closed-event presence flags.
        self._open_event_flags: list[bool] = [False] * num_events
        self._open_depth: int = 0
        self._event_ever_closed: list[bool] = [False] * num_events
        self._open_frame_has_closed_child: list[bool] = [False]

        # Ready handlers and active event indexes.
        self.ready_handlers_by_event: list[list[int]] = [[] for _ in range(num_events)]
        self._event_in_active_index: list[bool] = [False] * num_events
        self._ready_external: SortedSet[int] = SortedSet()
        self._root_ready_internal: SortedSet[int] = SortedSet()
        self._held_plain_events: SortedSet[int] = SortedSet()
        self._open_frame_ready: dict[int, SortedSet[int]] = {}
        self._active_open_frame_of_event: list[int] = [-1] * num_events

        # Active-only closed-producer paths (spent paths deactivate in O(log n)).
        self._active_closed_events_by_path: dict[int, SortedSet[int]] = {}
        self._active_closed_path_of_event: list[int] = [-1] * num_events
        self._active_closed_paths_by_depth: SortedDict[int, set[int]] = SortedDict()
        self._closed_push_log: list[int] = []

        # Single globally cached compatibility query state for the active frame.
        self._cached_query_frame: int = -1
        self._cached_query: _OpenFrameQueryState | None = None

        # Instrumentation counters for scaling tests.
        self.eligibility_checks: int = 0
        self.frame_parent_visits: int = 0

    # ===== Event registration & handler pulling =====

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
                self._ready_external.add(ev_idx)
        else:
            self.activate_internal_event(ev_idx, call_frame, triggered)

    def mark_held_plain_event(self, ev_idx: int) -> None:
        """Record that non-root event `ev_idx` has held plain calls waiting for a frame."""
        if ev_idx >= 0:
            self._held_plain_events.add(ev_idx)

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
        if p_frame == -1 or not triggered[ev_idx] or not self.ready_handlers_by_event[ev_idx]:
            return

        self._event_in_active_index[ev_idx] = True
        if p_frame == 0:
            self._root_ready_internal.add(ev_idx)
            return

        if self._frame_is_open[p_frame]:
            self._open_frame_ready.setdefault(p_frame, SortedSet()).add(ev_idx)
            self._active_open_frame_of_event[ev_idx] = p_frame
            return

        # Producer's frame already closed: enterable from root or any compatible frame.
        self._root_ready_internal.add(ev_idx)
        p_path_id = self._frame_path_id[p_frame]
        self._active_closed_path_of_event[ev_idx] = p_path_id

        path_events = self._active_closed_events_by_path.get(p_path_id)
        if path_events is None:
            path_events = SortedSet((ev_idx,))
            self._active_closed_events_by_path[p_path_id] = path_events
            depth = self._path_depth[p_path_id]
            self._active_closed_paths_by_depth.setdefault(depth, set()).add(p_path_id)
            self._closed_push_log.append(p_path_id)
        else:
            prev_min = path_events[0]
            path_events.add(ev_idx)
            if ev_idx < prev_min:
                self._closed_push_log.append(p_path_id)

    def pull_handlers(self, ev_idx: int) -> list[int]:
        """Take all queued ready handlers for `ev_idx` and eagerly deactivate `ev_idx`."""
        handlers = self.ready_handlers_by_event[ev_idx]
        if not handlers:
            return []
        self.ready_handlers_by_event[ev_idx] = []
        self._event_in_active_index[ev_idx] = False

        if self._external_flag[ev_idx]:
            self._ready_external.discard(ev_idx)
            return handlers

        self._root_ready_internal.discard(ev_idx)
        self._deactivate_open_frame_event(ev_idx)
        self._deactivate_closed_path_event(ev_idx)
        return handlers

    def _deactivate_open_frame_event(self, ev_idx: int) -> None:
        p_frame = self._active_open_frame_of_event[ev_idx]
        if p_frame == -1:
            return
        self._active_open_frame_of_event[ev_idx] = -1
        open_set = self._open_frame_ready.get(p_frame)
        if open_set is not None:
            open_set.discard(ev_idx)
            if not open_set:
                del self._open_frame_ready[p_frame]

    def _deactivate_closed_path_event(self, ev_idx: int) -> None:
        p_path_id = self._active_closed_path_of_event[ev_idx]
        if p_path_id == -1:
            return
        self._active_closed_path_of_event[ev_idx] = -1
        path_events = self._active_closed_events_by_path.get(p_path_id)
        if path_events is None:
            return

        path_events.discard(ev_idx)
        if not path_events:
            del self._active_closed_events_by_path[p_path_id]
            depth = self._path_depth[p_path_id]
            bucket = self._active_closed_paths_by_depth[depth]
            bucket.discard(p_path_id)
            if not bucket:
                del self._active_closed_paths_by_depth[depth]
            self._sync_cached_path(p_path_id, None)
        else:
            self._sync_cached_path(p_path_id, path_events[0])

    # ===== Frame lifecycle =====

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
        """Close `frame_idx`, discarding its open-frame index and cached query if owned."""
        self._frame_is_open[frame_idx] = False
        dropped = self._open_frame_ready.pop(frame_idx, None)
        if dropped:
            for queued_ev in dropped:
                self._active_open_frame_of_event[queued_ev] = -1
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

    # ===== Event selection & diagnostics =====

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
        """Return total entries currently retained across all internal event sets."""
        cached_entries = (
            len(self._cached_query.compat_events) if self._cached_query is not None else 0
        )
        return (
            len(self._root_ready_internal)
            + sum(len(s) for s in self._open_frame_ready.values())
            + sum(len(s) for s in self._active_closed_events_by_path.values())
            + cached_entries
        )

    def count_event_heap_entries(self, ev_idx: int) -> int:
        """Return how many internal event sets currently reference `ev_idx`."""
        count = 1 if ev_idx in self._root_ready_internal else 0
        count += sum(1 for s in self._open_frame_ready.values() if ev_idx in s)
        count += sum(1 for s in self._active_closed_events_by_path.values() if ev_idx in s)
        if self._cached_query is not None:
            count += sum(1 for e, _ in self._cached_query.compat_events if e == ev_idx)
        return count

    # ===== Root & nested lookup helpers =====

    def _find_next_root_event(self, held_plain_calls: dict[int, list[int]]) -> int:
        # 1. External events first (only enterable at root).
        if self._ready_external:
            return self._ready_external.pop(0)

        # 2. Active internal events (every active internal event is enterable at root).
        if self._root_ready_internal:
            return self._root_ready_internal.pop(0)

        # 3. Held plain calls needing a frame opened at root.
        while self._held_plain_events:
            ev_idx = self._held_plain_events.pop(0)
            if held_plain_calls.get(ev_idx):
                return ev_idx
        return -1

    def _sync_cached_path(self, p_path_id: int, new_min: int | None) -> None:
        state = self._cached_query
        if state is None:
            return
        old_min = state.compat_min_by_path.get(p_path_id)
        if old_min is None:
            return
        if old_min == new_min:
            return
        state.compat_events.discard((old_min, p_path_id))
        if new_min is None:
            del state.compat_min_by_path[p_path_id]
        else:
            state.compat_events.add((new_min, p_path_id))
            state.compat_min_by_path[p_path_id] = new_min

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

        # Walk up the canonical path trie until hitting a memoized ancestor.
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
        path_events = self._active_closed_events_by_path.get(p_path_id)
        if not path_events:
            return
        if not self._is_path_compatible(p_path_id, cur_path_id, open_depth, state.match_memo):
            return
        new_min = path_events[0]
        old_min = state.compat_min_by_path.get(p_path_id)
        if old_min == new_min:
            return
        if old_min is not None:
            state.compat_events.discard((old_min, p_path_id))
        state.compat_events.add((new_min, p_path_id))
        state.compat_min_by_path[p_path_id] = new_min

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

        # Fresh scan over only closed paths deep enough to contain all open events.
        state = _OpenFrameQueryState(cur_path_id, open_depth, len(self._closed_push_log))
        for depth in self._active_closed_paths_by_depth.irange(minimum=open_depth):
            path_set = self._active_closed_paths_by_depth[depth]
            if depth == 1:
                if cur_path_id in path_set:
                    self._offer_path_to_query_state(state, cur_path_id, cur_path_id, open_depth)
                continue
            for p_path_id in path_set:
                self._offer_path_to_query_state(state, p_path_id, cur_path_id, open_depth)

        if not state.compat_events:
            return None
        self._cached_query_frame = current_frame_idx
        self._cached_query = state
        return state

    def _find_next_nested_event(self, current_frame_idx: int) -> int:
        open_flags = self._open_event_flags

        # Candidate 1: events produced directly inside this still-open frame.
        open_set = self._open_frame_ready.get(current_frame_idx)
        cand_open = -1
        if open_set:
            for ev_idx in open_set:
                if not open_flags[ev_idx]:
                    cand_open = ev_idx
                    break

        # Candidate 2: events from compatible closed producer paths.
        state = self._get_or_update_query_state(current_frame_idx)
        cand_compat = -1
        if state is not None:
            for ev_idx, p_path_id in state.compat_events:
                if cand_compat != -1 and ev_idx >= cand_compat:
                    break
                if not open_flags[ev_idx]:
                    cand_compat = ev_idx
                    break
                for other_ev in self._active_closed_events_by_path[p_path_id]:
                    if not open_flags[other_ev]:
                        if cand_compat == -1 or other_ev < cand_compat:
                            cand_compat = other_ev
                        break

        if cand_open == -1:
            return cand_compat
        if cand_compat == -1 or cand_open <= cand_compat:
            return cand_open
        return cand_compat
