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
                                                       ValidatedGraph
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
- **`snapshot.py`**: Immutable `GraphSnapshot` (`nodes: Mapping[int, GraphNode]`) captured
  from live `Graph` objects or strict RFC-8259 `graph.json` v2 payloads.
- **`_ir_walk.py`**: `NodeCall` port maps and IR link iteration.
  [`tensor_view`](../ir/tensor_view.py) traces a view to its storage and maps
  scalar indices or contiguous slices to offsets in that storage.
- **`validator.py`**: Concrete graph validation (DAG acyclicity, types, concrete tensor
  shapes & `PTRDIFF_MAX` lower-bound byte checks, event trigger eligibility, full
  required-port wiring, storage checks for all writes, presence-only
  `params` checking, and chained `FieldAccess` flattening). Works on both pre- and post-DCE
  `GraphSnapshot`s.
  Before DCE, each input must match its producer's scalar or tensor kind and exact
  shape. The [family resolver](../registry/family.py) checks port types, rank and
  dimensions across all inputs, including every aggregate member. See the
  [validation tests](../../../tests/prep/test_validator_and_dce.py). Scalar and tensor lists
  can be empty. A list length can bind the same template parameter as a tensor dimension.
- **`dce.py`**: Visibility-root dead code elimination: drops nodes unreachable from
  `outputs`, `always_live` nodes, and `extra_roots` without modifying surviving nodes or
  altering node IDs, returning a `ValidatedGraph` with `snapshot.dead_params` populated.
- **`access_table.py`**: Dense per-method `AccessTable` and `MethodAccess` using canonical
  `tapeout.ir.refs.Endpoint` directly.
- **`call_graph.py`**: transparent view/gather resolution (indices and slices depend
  only on the gather elements they read), synthetic event-join and
  external readiness markers, and deterministic runtime call dependency lowering.
- **`pipeline.py`**: High-level `prepare_graph` facade.

## Data and events

Ordinary inputs and view sources take data endpoints (`ExternalRef` or `OutputRef`).
A gather slot takes a scalar endpoint or a tensor element. In graph JSON an element
has a `tensor` spec and `indices`. Event ports take `EventRef(trigger, data)`.
An export can use a data or event reference. Live IR construction and
[wire decoding](snapshot.py) reject the wrong kind.
Validation and dead code elimination follow both endpoints of an event, even if
only an export uses it.

Tensor dimensions, indices, slice coordinates and transpose axes must be integers
in both [raw IR](../ir/nodes.py) and JSON. Neither accepts `True` or `1.5` as `1`.
Typed indexing (`x[i]`) also accepts NumPy integers.

For `NodeCall.map_shape`, each tensor input must have the same rank as the result.
Each dimension must match the result or be 1. Validation checks the original scalar
registry contract, then records the [mapped ports](../registry/mapping.py) in `ValidatedGraph.node_defs`.
Two calls of the same node can map different inputs or use different shapes.
`NodeCall.map_expr` groups mapped, stateless nodes whose only method is `compute`.
See the [mapping errors](../../../tests/prep/test_mapping.py).

`PreparedGraph.external_events` includes inputs named only in a trigger group.
Each declaration in `prepared.validated.snapshot.trigger_groups` has a `name`,
`externals` and a boolean `slow` flag. Graph JSON requires all three fields.
The default `all` group can only be declared to [make it slow](../compile/README.md).
It must list either no externals or every external. Other groups need at least one.

`NodeCall.output_shapes` records the result for every output with a
[shape function](../codegen/README.md#tensor-output-shapes). Prep checks those shapes
without importing the functions. It rejects missing entries and entries for other ports.

`EventLogger(x.trigger_like(tick))` samples `x` when `tick` fires. An ordinary reader
of `x` waits for `x`, not `tick`. A reader of the logger's `last` waits for the handler
that writes it. See the [call graph tests](../../../tests/prep/test_access_table_and_call_graph.py).

## `MethodAccess.upstream_reads` vs. Storage / Gather-Copy Attachment

`MethodAccess.upstream_reads` is the **deduplicated upstream scheduling dependency set**
obtained by flattening through transparent views and gathers — NOT necessarily the raw
storage buffer read by the method.

Consider `VecSum(gather(x, x))`:
- `VecSum.compute`'s `MethodAccess.upstream_reads` is `(ExternalRef("x"),)` because
  scheduling only needs `x` to be ready before `VecSum` runs.
- Downstream gather/copy planning must resolve against `validated.snapshot.nodes`'s
  IR input links **before** flattening so it sees the `TensorGather` node and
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
- **Same-node ordering**: Every earlier-declared external handler on a node precedes every
  later-declared external handler on a distinct external (matching Breadboard
  `builder.rs:1169-1185`), and all `EVENT_HANDLER` calls on a node precede its `COMPUTE`.

## Runtime parameter identity

Unlike Breadboard, Tapeout keeps two calls to a parameterized node distinct even when they have identical inputs and defaults. A compiled board can then load different values for the two calls without changing its graph. Reuse the same edge to share an assignment. Parameterless calls and fixed literals still deduplicate.

`GraphSnapshot` accepts sparse node IDs. Both `nodes` keys and eliminated parameter IDs in `dead_params` must be integers from `0` through `2**64 - 1` to match the C++ parameter selectors. Booleans and other invalid IDs raise `GraphLoadError`.

Use [`tapeout.compile.export_params_json(graph)`](../compile/params.py) for the JSON passed to `create`. A graph or wire snapshot includes all assignments. `export_params_json(prepared.validated.snapshot)` omits eliminated owners without renumbering surviving nodes. Each record uses the first `unique_name` in sorted order, or `node_id` if unnamed. See the [runtime parameter tests](../../../tests/prep/test_runtime_params.py).

Records with `node_id` are valid only for the graph they were exported from.
To edit parameters by name, give the nodes a `.unique_name("mix")` or `.unique_name("win")` before compiling.

```python
import json

from tapeout.compile import export_params

records = export_params(graph)  # or json.load(file)
params = {r["unique_name"]: r for r in records if "unique_name" in r}
params["mix"]["value"]["cap"] = 3.5
params["win"]["values"][1] = 11
params_json = json.dumps(records)
```

A mapped node uses `value` for a shared parameter or `values` for separate values per element. The board checks the values at load.

## Live vs. Wire `NodeCall.params` Handling

`prep` treats `NodeCall.params` as an opaque JSON/Python descriptor and only checks
presence against `node_def.params` (schema/value decoding belongs to Python graph
construction and runtime C++ `nlohmann::json` loading).
- **Live snapshots (`snapshot_from_graph`)** preserve typed, hashable `NodeCall.params`.
- **Wire snapshots (`load_graph_json` / `load_graph_dict`)** decode JSON objects into
  `DecodedParamStruct` and reject explicit top-level `"params": null` with `GraphLoadError`.
  A mapped call can supply `per_element_params` instead of `params`. Its outer dimensions
  must match `map_shape`. The loader preserves these values as `PerElement` in the snapshot.
