# `tapeout.compile` — End-to-End Graph Lowering & Compilation

`tapeout.compile` connects the graph preparation, gather allocation, event-aware sorting, and
C++20 emission stages into a single compiler pipeline:

```text
Graph / GraphSnapshot + RegistrySpec
  │
  ▼  tapeout.prep.prepare_graph()
PreparedGraph  (invariant original node IDs, AccessTable, CallGraph, dead_params)
  │
  ▼  tapeout.gather.plan_graph_gathers(..., extra_immovable=immovable_for_emit(...))
GatherAllocationPlan  (in-place nestings + single-hop copies)
  │
  ▼  tapeout.compile.lower_schedule() -> tapeout.sort.topological_sort()
LoweredSchedule  (construction order, init_copies, full + per-trigger-group ExecutionPlans)
  │
  ▼  tapeout.compile.lower_board() -> tapeout.emit.check_board()
BoardSpec
  │
  ▼  tapeout.compile.compile_board() -> tapeout.emit.emit_board()
C++20 source bundle + linker export files
```

## Entry Points

- **`compile_board(graph, registry, ...)`**: Compiles a `Graph` or `GraphSnapshot` directly to
  the C++20 source bundle returned by `emit_board`.
- **`lower_board(graph, registry, ...)`**: Stops at a `check_board`-validated `BoardSpec`.
- **`lower_schedule(prepared, gather_plan=None, ...)`**: Lowers a `PreparedGraph` into an
  `ExecutionGraph`, construction order, `init_copies`, and sorted entry plans.
- **`export_params_json(source, ...)`**: Serializes bound `NodeCall.params` from a live `Graph`
  or `GraphSnapshot` (pre- or post-DCE) into the RFC-8259 JSON array expected by
  `<tapeout/board.h>` `create()`. `tapeout.ir.encode_wire_value` converts one parameter value
  to the same JSON-ready form. A `tapeout.ir.DecodedParamStruct` keeps its original field names
  even inside a dataclass or Pydantic model. For example, `{"bounds": {"min": 1}}` stays
  unchanged after `load_graph_json(graph.to_json())`.

`graph.add_constant(value, F64)` fixes a scalar at compile time. A board can expose it directly or copy it into a gather before a consumer initializes. Neither use needs a runtime assignment. See the [gather test](../../../tests/compile/test_compile_board.py).

## Testing Note

The inline `compile_cpp` smoke tests in `tests/compile/test_compile_board.py` are a temporary
stopgap. Avoid adding more ad-hoc C++ compilation inside Python tests; once the proper
compile-to-server-`dlopen` workflow is built, migrate E2E execution tests onto it and keep
Python tests focused on lowering and `BoardSpec` verification.
