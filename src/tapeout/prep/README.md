# `tapeout.prep` — Graph Preparation Frontend

`tapeout.prep` is the compiler frontend sitting between Python/wire Graph IR (`tapeout.ir`)
and downstream scheduling / memory planning (`tapeout.sort`, gather allocation, codegen).

## Pipeline

```
  Live tapeout.ir.Graph ──► snapshot_from_graph() ──┐
                                                    ├──► GraphSnapshot
  graph.json v2 text ────► load_graph_json() ───────┘         │
                                                              ▼  (prep/02)
                                                       validate_graph()
                                                              │
                                                              ▼
                                                       ValidatedGraph
                                                              │  (prep/02)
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

- **`errors.py`**: Exception hierarchy (`GraphPrepError`, `GraphLoadError`, plus re-exported
  `tapeout.registry.RegistryError`).
- **`registry.py`**: Thin immutable planner lookup index (`NodeRegistry`, `NodeDef`,
  `TypeDef`) built directly over `tapeout.registry.RegistrySpec`. All v2 wire parsing and
  C++ structural rules live in `tapeout.registry`; this module only precomputes O(1) read,
  write, method, and field tables once at construction.
- **`snapshot.py`**: Immutable `GraphSnapshot` capture from live `Graph` objects and strict
  RFC-8259 `graph.json` v2 deserialization.

## Live vs. Wire `NodeCall.params` Handling

- **Live snapshots (`snapshot_from_graph`)** preserve the typed, hashable `NodeCall.params`
  value as-is (e.g. a generated frozen Pydantic `BaseModel` struct or Python scalar).
- **Wire snapshots (`load_graph_json` / `load_graph_dict`)** decode JSON param objects into
  the single immutable, hashable `DecodedParamStruct` container while keeping scalars native
  (preserving quoted IEEE-754 wire tokens `"NaN"`, `"Infinity"`, `"-Infinity"` as strings
  until schema-directed parameter validation).
- **Omitted vs. explicit `null`**: `ir.serialize` only writes `"params"` when
  `node.params is not None`. Accordingly, an omitted `"params"` key decodes to `params=None`,
  while an explicit `"params": null` at the wire boundary is rejected with `GraphLoadError`.
