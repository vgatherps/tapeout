# `tapeout.gather` — Flat Bag-of-Scalars Gather Allocation Planner

This package plans **where each scalar lives** when one or more `TensorGather`
nodes assemble scalar values into contiguous tensor buffers.

## Why It Is Flat (Zero `TypeRegistry`, Zero Byte Offsets)

Under Tapeout's typed `struct Board` execution model:

- Every `TensorGather` gathers **scalars** (never another gather buffer).
- Each gather buffer is a typed array `T[N]` on the board, addressed by a
  0-based typed **`element_index`** rather than raw byte offsets.

Because gather buffers never nest inside one another, nesting is strictly
**single-level**, copies are strictly **single-hop**, and the planner needs no
`TypeRegistry` or byte-size metadata.

## Allocation Formalism

A `GatherBuffer` lists data endpoints (`OutputRef` or `ExternalRef`) in column-major
order. Given these buffers and a set of `immovable` endpoints:

> Slot `p` of buffer `B` holds canonical source `e` **in-place** if and only if
> `e` is movable (`e not in immovable`), `B` is `e`'s **winner buffer**, and `p`
> is `e`'s **first occurrence** in `B`. Every other slot receives a single-hop
> `GatherCopy` from `e`.

Intra-buffer duplicates therefore nest at their first slot and copy into every
subsequent slot.

## Conflict Scoring & Deterministic Tie-Breaking

When multiple buffers want the same movable source `e`, only one buffer can own
`e`'s storage in-place; the others must copy it.

1. Score each buffer by its count of distinct **uncontested movable** sources
   (movable sources wanted by *exactly one* buffer).
2. The wanting buffer with the highest score wins `e`.
3. Ties break deterministically to the **lowest `buffer_id`**.

Why uncontested movable sources (and not all distinct movable sources)?
Consider three buffers:

```text
buffer 10: [a, s, t]   -> 0 uncontested movable sources
buffer 11: [a, u]      -> 1 uncontested movable source (u)
buffer 12: [s, t]      -> 0 uncontested movable sources
```

Counting all distinct movable sources would wrongly give buffer `10` a higher
score than buffer `11`. Counting only uncontested movable sources awards `a` to
buffer `11` (score 1 > 0), while `s` and `t` tie-break to buffer `10` (10 < 12).

### Why Keep Breadboard's `inplace_eligible_count` Score vs First-Occurrence?

In the flat scalar model, nesting any movable scalar saves exactly one scalar
copy regardless of which contending buffer wins — so a simpler "first-occurrence
in sorted `buffer_id` order" rule produces the exact same total copy count.
Tapeout deliberately retains Breadboard's `inplace_eligible_count` score for two
reasons:

- **Breadboard placement parity**: matches `gather_plan.rs` placement decisions
  identically across shared test cases and downstream schedule diffs.
- **Locality / grouping bias**: pulls contested scalars into larger, more
  self-contained buffers (those that already own more uncontested scalars)
  rather than scattering ownership into tiny or heavily-shared buffers.

All outputs of `GatherAllocationPlan` are emitted in deterministic order:
- `nesting_allocations`: strictly increasing `(buffer_id, element_index)`
- `copy_operations`: strictly increasing `(dest_buffer_id, dest_index)`
- `copy_source_groups`: strictly increasing `(dest_buffer_id, dest_indices[0])`

## Immovable Sources

Some scalars cannot be relocated into a gather buffer's backing array:

- **Immutable outputs (`ConstOut`)**: nodes with immutable compile-time outputs live in read-only `constexpr` storage and are pinned by `tapeout.compile.immovable_for_emit` (or `extra_immovable`), so each gather slot gets a copy.
- **View outputs**: `FieldAccess` (port `"field"`) and `TensorIndex` (port
  `"element"`) borrow sub-objects of an existing struct or tensor, so the graph
  adapter marks them immovable automatically.
- **User pins (`extra_immovable`)**: callers can pin any additional `Link`s
  (such as externals, event outputs, or immutable `ConstOut` outputs when targeting
  `tapeout.emit`). The adapter canonicalizes every pin via `data_of(link)`, so
  passing either `x.ref` (`EventRef(x, x)`) or `x.trigger_like(tick).ref`
  (`EventRef(tick, x)`) pins `x` — never `tick`.

## Repeated sources

`CopySourceGroup` lists the destination slots copied from one endpoint in one
buffer. In `[x, x, x]`, if `x` lives in slot 0, the group covers slots 1 and 2.
If `x` is pinned, the group covers all three. [Scheduling](../compile/README.md)
orders the copies after the writer of `x`. See the
[allocation tests](../../../tests/gather/test_gather_plan.py).

## Post-DCE Graph Adapter (`HasNodes`, Zero `prep` Coupling)

`graph_adapter` accepts any `HasNodes` object (anything exposing a read-only
`.nodes: Mapping[int, GraphNode]` property — `Graph`, `GraphSnapshot`, etc.) or
a plain `Mapping[int, GraphNode]`, without importing `tapeout.prep`.

Planning on post-DCE surviving nodes matters: a dead gather `[x, y]` appearing
before a live gather `[x, x]` would otherwise steal `x` (because it uniquely
owns `y`), forcing two copies into the live buffer instead of nesting `x` at
slot `0`. Because DCE preserves original graph node IDs without compaction,
every `buffer_id` and `extra_immovable` `OutputRef` stays in one invariant
node-ID space before and after DCE — zero remapping is ever needed.

Use `extract_gather_inputs(source, extra_immovable=...)` when you want both the
extracted `(buffers, immovable)` pair (e.g. for `validate_gather_plan`) and
`plan_graph_gathers(source, extra_immovable=...)` for one-shot planning.

```python
from tapeout.gather import extract_gather_inputs, plan_graph_gathers, validate_gather_plan

plan = plan_graph_gathers(validated.snapshot, extra_immovable={pinned_ref})
buffers, immovable = extract_gather_inputs(validated.snapshot, extra_immovable={pinned_ref})
validate_gather_plan(plan, buffers, immovable=immovable)
```

## Future Extensions (Out of Scope for v1)

- **Stay flat**: keep gather planning single-level with no buffer aliasing or
  recursive placement.
- **Static selection & repetition stay in Python**: operations such as
  `take([2, 0, 2])` and row/column/diagonal extraction remain in Python /
  `LazyBag` until materialized.
- **Contiguous-run dense stacking (targeted future IR extension)**: represent
  dense stacking as `(source endpoint, start, count)` runs in typed elements with
  destination offsets computed as prefix sums of counts.
