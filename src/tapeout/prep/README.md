# `tapeout.prep` — Graph Preparation Frontend

`tapeout.prep` is the compiler frontend sitting between Python/wire Graph IR (`tapeout.ir`)
and downstream scheduling / memory planning (`tapeout.sort`, gather allocation, codegen).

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
                                                              │  (prep/03)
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
- **`_params.py`**: Schema-directed validation of live typed (`BaseModel` / scalar) and
  wire-decoded (`DecodedParamStruct` / scalar) `NodeCall.params` values against `ParamsSpec`
  and `ParamBounds`.
- **`validator.py`**: Pre-DCE concrete graph validation (DAG acyclicity, types, concrete
  tensor shapes & `PTRDIFF_MAX` lower-bound byte checks, `EventRef` event-port invariants,
  storage checks for all emitted writes including `cleanup`, and chained `FieldAccess`
  flattening).
- **`dce.py`**: Visibility-root dead code elimination over active-method wires and dense
  node-ID compaction (`dataclasses.replace` preserves `params`, `nttp_args`, and
  `map_variant`).

## Active-Method Selection vs. Phase-Specific Rules

All stages share ONE active-method rule in `_ir_walk.py`: a `NodeCall`'s emitted methods
are `init`, `compute`, `cleanup`, and every `event` handler whose `event_port` is wired.
Phase-specific questions stay cleanly separated:

- **Pre-DCE validation** validates *all* wires on every node (even dead ones or wires only
  consumed by unwired handlers) and validates concrete tensor storage shapes for writes of
  *every emitted method* (including `cleanup`).
- **Readable outputs** exclude `cleanup`-only writes; **runtime event triggers** include
  only `compute` and wired `event` handlers.
- **DCE** follows and retains only wires belonging to active methods, stripping dead
  unwired-handler wires from surviving `NodeCall`s.

## Live vs. Wire `NodeCall.params` Handling

- **Live snapshots (`snapshot_from_graph`)** preserve typed, hashable `NodeCall.params`.
- **Wire snapshots (`load_graph_json` / `load_graph_dict`)** decode JSON objects into
  `DecodedParamStruct` and reject explicit top-level `"params": null` with `GraphLoadError`.
