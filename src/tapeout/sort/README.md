# `tapeout.sort` — Event-Aware Topological Sort

`tapeout.sort` turns an IR-independent dependency graph (`ExecutionGraph`) with conditional
events into a validated hierarchical execution schedule (`ExecutionPlan`).

## Why Event-Aware Topological Sort Differs from Plain Kahn's Algorithm

A plain topological sort (Kahn's algorithm) produces a flat linear order of nodes. That works
when every node executes unconditionally, but reactive signal graphs have **conditional
events** — both *external* entry events (e.g., market ticks, timers) and *internal* events
emitted by producer nodes during execution.

If a node only needs to run when event `E` fires, emitting it at root wastes work (or reads
uninitialized event state). Instead, `tapeout.sort` nests nodes inside conditional
`ExecutionFrame` blocks (`if (event_fired(E)) { ... }`), while still respecting every data
dependency across events and allowing an event frame to **split** across multiple blocks when
an intervening dependency requires leaving and later re-entering `E`.

## The Five Soundness Rules (R1–R5)

Every `ExecutionPlan` is independently verified in a single linear pass by
`validate_plan` (`validation.py`) against five soundness rules:

- **R1 (Complete & Acyclic)**: Plan metadata matches the graph; every node appears exactly
  once, strictly after all of its dependencies; no unknown nodes/events or dual
  external+internal events exist.
- **R2 (Well-Nested Frames)**: External event frames open only at root; no event frame may
  enclose another frame of the same event (events along any open stack path are distinct).
- **R3 (Producer Dominance)**: An internal event frame `E` may open only *after* its
  registered producer `P(E)` has executed, and every event currently open on the stack must
  also have enclosed `P(E)`: `Open(current_frame) ⊆ Events(frame_of(P(E)))`.
- **R4 (Handler Placement)**: Every `EventHandler(event=E)` runs directly inside an
  `ExecutionFrame` for `E`.
- **R5 (Plain-Call Subsumption)**: Every `PlainNode` runs in a frame whose event ancestry
  equals the intersection (LCA in the event-parent tree) of its dependencies' anchor events
  (or at root if dependency-free).

## Producer Frame vs. Shared Event Ancestry (Split Frames)

A crucial distinction in event-aware sorting is the difference between:

1. **The frame where a producer ran** — the set of enclosing events on the stack when `P(E)`
   executed. This governs *where* a frame of `E` is allowed to open (Rule 3).
2. **The event ancestry shared by a plain call's dependencies** — the LCA in the event-parent
   tree. This governs *which* frame a plain call must execute in (Rule 5).

Because an internal event frame can be **split** and reopened later, a frame of `E` may open
at root or inside any subset of `P(E)`'s enclosing events, even after `P(E)`'s own frame has
closed:

```text
External E1, E2; N1 in E1 emits internal E3.
N2 runs in E2. N4 (handler of E3) depends on N2.
N3 (handler of E3) runs in E3; N5 (plain) depends on [N3, N4].

Schedule when N3 has no dependency on N6:
  E1{ N1  E3{ N3 } }  E2{ N2 }  E3{ N4  N5 }  E1{ N6 }
      │   └── E3 opens inside E1 (producer N1's open frame)
      └── E1 closes; E2 runs at root
                                └── E3 reopens at root (∅ ⊆ {E1})
                                    N5's deps N3 & N4 share anchor E3 -> N5 runs in E3
```

Notice that `N5` runs in the *reopened* root `E3` frame even though `E3`'s producer `N1` ran
inside `E1`: `E3`'s event ancestry is `E1 → E3`, both `N3` and `N4` are anchored in `E3`, and
Rule 3 allows `E3` to reopen at root because `∅ ⊆ {E1}`.

## Closed-Path Eligibility & Bounded Retained State (`_FramePathIndex`)

Checking Rule 3 naively — scanning every ready internal event and walking its producer's
frame chain on every frame transition — wastes work on common frame patterns and can retain
excessive candidate state if cached independently for every suspended stack frame.

`_FramePathIndex` (`_event_index.py`) separates active internal events into two regimes:

- **Producer frame still open**: An event `E` produced in an open frame `F` can only be
  entered from `F` itself (never from a deeper child frame), and `F` cannot exit while `E`
  has ready handlers. `E` is pushed directly into `F`'s dedicated `_UniqueMinHeap` in
  O(log E) time with O(1) lookup at `F`.
- **Producer frame already closed**: Every frame instance is interned into a canonical
  **path trie** keyed by `(parent_path_id, event_idx)` (physical ancestry and depth live
  solely on the trie, never duplicated per frame opening). Active closed events are grouped
  by their producer's `path_id` (and bucketed by depth), and spent paths deactivate in O(1)
  as soon as their last active event is pulled.
- **Fast O(1) checks before walking**:
  - Root frames pop directly from `_ready_external` / `_root_ready_internal` without any
    path checks.
  - A newly opened frame whose event has never previously closed and has had no closed child
    cannot appear on any closed producer path and short-circuits closed-path lookup in O(1).
  - Exact-path (`p == cur_path_id`) and direct-child (`path_parent[p] == cur_path_id`)
    closed paths succeed in O(1) with zero parent walks.
- **Single globally cached `_OpenFrameQueryState`**: When an open non-root frame `F` finds
  at least one compatible closed path, `_FramePathIndex` caches a single
  `_OpenFrameQueryState` globally (containing `match_memo`, `compat_heap`, and a monotonic
  `log_cursor` into `closed_push_log`). Returning from child frames that find zero compatible
  closed paths preserves `F`'s cache; when another frame finds compatible closed paths, it
  replaces the single cache immediately, and exiting the cached frame clears it.

**Complexity bounds**:
- **Retained state**: Strictly bounded by O(N + E) across all heaps and active-frame state
  (at most one cached candidate heap globally, never Θ(d²) across suspended stack frames).
- **Common regimes**: O(log E) per event for root frames, open-frame producers, and
  direct-parent unwinds; O(touched trie nodes) per frame build via `match_memo`.
- **Worst-case time**: Because at most one active-frame cache is kept at a time, if deeply
  nested frames repeatedly alternate compatible closed-path queries while `P` distinct closed
  paths remain active at depth ≥ `open_depth`, each cache replacement rebuilds over the
  currently active closed paths (up to O(P · depth) trie walks per replacement).

## Frame-Entry Cut Policy & AOT `CutContinuation` Semantics

To prevent generated AOT functions from growing unboundedly large, `_CutTracker` inserts
`CutContinuation` split markers between weight-bearing nodes:

- **Weight-0 free queue**: Nodes with `weight == 0` bypass the scheduler (draining FIFO
  before weighted nodes) and never trigger cuts.
- **Frame-entry accounting**: Entering a frame saves the parent's `weight_since_last_cut`
  and resets the counter to `0` so a child frame never starts with a spurious leading cut
  inherited from its parent.
- **Frame-exit classification**:
  - A **legitimate** frame (`has_materializing == True`) resets the parent's cut weight to
    `0` and increments `cut_epoch` (it already forms a natural codegen boundary).
  - A **trivial** frame (containing only `materializes=False` synthetic nodes) restores the
    parent's saved weight and does not bump `cut_epoch`, so parent accumulation continues
    uninterrupted.

- **Continuation cut register clearing (Tapeout AOT policy)**: Whenever a `CutContinuation`
  is emitted or a legitimate frame exits, register-live edges are cleared (`clear_all()`)
  because AOT chunk boundaries spill values to storage; `storage_frontier_edges` is
  preserved until each edge's last consumer runs.

## Live-Variable & Storage-Frontier Tracking (`LiveVariableTracker`)

`LiveVariableTracker` (`live_tracker.py`) enforces a **single-writer-per-`EdgeId`** contract
(matching Breadboard's `(call, port)` edge keying — each `EdgeId` may be produced by at most
one `NodeId`, verified in both `validate_graph` and `LiveVariableTracker.__init__`) and
distinguishes two lifetimes for every data edge that has at least one consumer:

1. **Register-live edges (`live_edges`)**: Produced edges currently hot in registers.
   Cleared on every `OPAQUE_CALL` (register clobber), every `CutContinuation`, and every
   legitimate frame exit.
2. **Storage-frontier edges (`storage_frontier_edges`)**: Produced edges that still have
   at least one unscheduled consumer. Never cleared by opaque calls, cuts, or frame exits;
   an edge retires only when its final consumer executes.

Query and maintenance costs are cleanly separated:

- **O(1) candidate-loop burst queries**: `count_live`, `count_storage_frontier`,
  `consumes_live`, and `is_retiring_or_consumes_live` execute in strictly **O(1)** time
  with zero edge scans using three incremental per-node counters (`_live_input_count`,
  `_retiring_frontier`, `_retiring_live`) backed by `remaining_xor[e]` (bitwise XOR of
  unscheduled consumer indices, identifying the sole remaining consumer in O(1) when
  `remaining[e] == 1`).
- **Per-selected-call cut transition checks**: `compute_delta(node)` and
  `storage_delta(node)` (called only for the single selected node on cut evaluation, never
  inside candidate scan loops) read `retired` in O(1) from `_retiring_live` /
  `_retiring_frontier` and compute `created` directly over `node`'s own outputs in
  `O(out_degree(node))` (accurately handling self-consumed sole and shared edges).
- **Unconditionally linear maintenance**: Because each `EdgeId` has at most one producer,
  each edge enters and leaves `live_edges` at most once per sort, bounding total edge-incidence
  maintenance across `mark_node_scheduled` and `clear_all` to `O(V + ∑ deg(e))`.

## Frontier / Stack-Cut Headroom Scheduler (`FscHeadroomScheduler` & `FscHeadroomPolicy`)

`FscHeadroomScheduler` (`scheduler.py`, default scheduler for `topological_sort`) balances
register locality against storage-frontier growth using two signals — the storage
**F**rontier and **S**tack-**C**ut (`cut_epoch`) boundaries:

- **Sticky cohorts**: Ready arrivals are grouped into fixed-size batches (`cohort_n`,
  default 16) split into `inline` and `opaque` FIFO deques. By default the scheduler stays
  sticky to the active `ExecutionClass` within the newest cohort.
- **Two-tier headroom widening**: While in inline mode and both register pressure
  (`live_count < n_headroom`, default 10) and storage pressure
  (`storage_frontier_count < frontier_cap`, default 32) stay below cap, the scheduler
  reaches back up to `reach` older cohorts to widen inline runs before taking an opaque
  clobber.
- **Cut-epoch flip**: Seeing a new `cut_epoch` switches to opaque mode immediately, since
  registers are already cold at a chunk boundary.
- **Burst break**: During long opaque runs (`opaque_run >= break_burst`, default 4) under
  an elevated storage frontier (`storage_frontier_count >= n_headroom`), if at least
  `break_chunk` (default 4) reachable inline nodes satisfy
  `view.is_retiring_or_consumes_live(node)`, the scheduler interleaves the first such
  inline node from the newest qualifying cohort to drain the frontier.
- **Clean separation between `Scheduler` queue and reusable factory**: `FscHeadroomScheduler`
  implements the `Scheduler` protocol directly (`add_ready`, `next_node`), so subclassing
  and overriding queue methods works cleanly; instances are single-use across sorts (reusing
  an already-bound `FscHeadroomScheduler` raises `SortError`). For repeated sorts, pass the
  stateless frozen factory `FscHeadroomPolicy(config)` (or any zero-argument
  `SchedulerFactory = Callable[[], Scheduler]`).

## Module Layout

| Module | Responsibility |
| --- | --- |
| `types.py` | Immutable plan items (`slots=True`), `ExecutionGraph`, `ExecutionHints`, `ExecutionPlan` |
| `validation.py` | Independent single-pass R1–R5 plan verifier (`validate_plan`) |
| `guards.py` | Event-chain lineage (`EventChains`) and guard bitset computation (`PlanGuards`) |
| `reachability.py` | Reachability queries (`ReachabilityIndex`, `forward_closure`, `restrict_to`) |
| `_event_index.py` | `_UniqueMinHeap` and `_FramePathIndex` (frame tree, path trie, closed-path cache) |
| `live_tracker.py` | Single-writer refcounted `LiveVariableTracker` (register-live vs. storage-frontier) |
| `scheduler.py` | `SortView`, `Scheduler`, `SchedulerFactory`, `FifoScheduler`, `HeadroomConfig`, `FscHeadroomScheduler`, `FscHeadroomPolicy` |
| `engine.py` | `validate_graph`, `_IndexedGraph`, `_CutTracker`, `_SortView`, `_SortEngine`, `topological_sort` |
