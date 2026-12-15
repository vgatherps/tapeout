# `tapeout.prep` — Graph Preparation Frontend

`tapeout.prep` is the compiler frontend sitting between Python/wire Graph IR (`tapeout.ir`)
and downstream scheduling / memory planning (`tapeout.sort`, gather allocation, codegen).
The single entry point `prepare_graph(graph, registry)` runs all four stages in order.

## Pipeline

```
  Live tapeout.ir.Graph ──► snapshot_from_graph() ──┐
                                                    ├──► GraphSnapshot
  graph.json v2 text ────► load_graph_json() ───────┘         │
                                                              ▼
                                                       validate_graph()
                                                              │
                                                              ▼
                                                       ValidatedGraph
                                                              │
                                                              ▼
                                                     eliminate_dead_nodes()
                                                              │
                                                              ▼
                                                       CompactedGraph
                                                              │
                                                              ▼
                                              build_access_table_and_call_graph()
                                                              │
                                                              ▼
                                                        PreparedGraph
```

## Module Boundaries

- **`errors.py`**: Exception hierarchy (`GraphPrepError`, `GraphLoadError`,
  `GraphValidationError`, plus re-exported `tapeout.registry.RegistryError`).
- **`registry.py`**: Thin immutable planner lookup index (`NodeRegistry`, `NodeDef`,
  `TypeDef`) built directly over `tapeout.registry.RegistrySpec`.
- **`snapshot.py`**: Immutable `GraphSnapshot` capture from live `Graph` objects and strict
  RFC-8259 `graph.json` v2 deserialization.
- **`_ir_walk.py`**: Single source of truth for 6-bucket `NodeCall` port maps, IR link
  iteration, and canonical active-method selection (`active_methods`,
  `readable_output_methods`, `runtime_event_methods`, `active_read_ports`).
- **`validator.py`**: Pre-DCE concrete graph validation (DAG acyclicity, types, concrete
  tensor shapes & `PTRDIFF_MAX` lower-bound byte checks, `EventRef` event-port invariants,
  storage checks for all emitted writes including `cleanup`, presence-only `params`
  checking, and chained `FieldAccess` flattening).
- **`dce.py`**: Visibility-root dead code elimination over active-method wires and dense
  node-ID compaction (`dataclasses.replace` preserves `params`, `nttp_args`, and
  `map_variant`).
- **`access_table.py`**: Dense per-method `AccessTable` and `MethodAccess` using canonical
  `tapeout.ir.refs.Endpoint` directly.
- **`call_graph.py`**: O(V + E) transparent view/gather resolution (shared `_DepNode` DAGs
  plus direct `TensorIndex(TensorGather)` element selection), synthetic event-join and
  consumed-marker synthesis, and deterministic runtime call dependency lowering.
- **`pipeline.py`**: High-level `prepare_graph` facade.

## `MethodAccess.upstream_reads` vs. Storage / Gather-Copy Attachment

`MethodAccess.upstream_reads` is the **deduplicated upstream scheduling dependency set**
obtained by flattening through transparent views and gathers — NOT necessarily the raw
storage buffer read by the method.

Consider `VecSum(gather(x, x))`:
- `VecSum.compute`'s `MethodAccess.upstream_reads` is `(ExternalRef("x"),)` because
  scheduling only needs `x` to be ready before `VecSum` runs.
- Downstream gather/copy planning must resolve against `compacted.snapshot.nodes`'s
  compacted IR input links **before** flattening so it sees the `TensorGather` node and
  emits the copy into slot 1 before `VecSum` executes.

## Synthetic Calls & Ordering Rules

- **`SYNTHETIC_EVENT_JOIN`**: Synthesized when 2+ runtime calls write the same internal
  event port; `PreparedGraph.event_producers[ev]` points to the single scheduling producer
  (writer or join), while `AccessTable.event_writers_of(ev)` retains only real method
  writers.
- **`SYNTHETIC_EXTERNAL_HANDLER`**: Synthesized per external input *only when actually
  consumed* as a dependency by a runtime call (using the exact same skip rule as
  `_build_call_deps`). A `Counter` triggered solely by `tick` keeps `tick` in
  `external_events` without emitting an unreferenced synthetic `tick` marker; adding an
  ordinary reader of `tick` restores the marker.
- **`SYNTHETIC_EVENT_HANDLER`**: Synthesized per internal `EventRef` trigger encountered
  through ordinary reads or transparent views/gathers so event-frame guards survive
  flattening.
- **Same-node ordering**: Every earlier-declared external handler on a node precedes every
  later-declared external handler on a distinct external (matching Breadboard
  `builder.rs:1169-1185`), and all `EVENT_HANDLER` calls on a node precede its `COMPUTE`.

## Live vs. Wire `NodeCall.params` Handling

`prep` treats `NodeCall.params` as an opaque JSON/Python descriptor and only checks
presence against `node_def.params` (schema/value decoding belongs to Python graph
construction and runtime C++ `nlohmann::json` loading).
- **Live snapshots (`snapshot_from_graph`)** preserve typed, hashable `NodeCall.params`.
- **Wire snapshots (`load_graph_json` / `load_graph_dict`)** decode JSON objects into
  `DecodedParamStruct` and reject explicit top-level `"params": null` with `GraphLoadError`.
