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
  `tapeout::abi::Descriptor::create` in `<tapeout/board_abi.hpp>`. `tapeout.ir.encode_wire_value` converts one parameter value
  to the same JSON-ready form. A `tapeout.ir.DecodedParamStruct` keeps its original field names
  even inside a dataclass or Pydantic model. For example, `{"bounds": {"min": 1}}` stays
  unchanged after `load_graph_json(graph.to_json())`.

Registered `ConstOut` nodes (such as `tapeout::ConstantF64` and `tapeout::ConstantF32`) fix outputs at compile time as `inline constexpr` storage. A board can expose them directly or copy them into a gather before a consumer initializes, with no runtime assignment. See the [gather test](../../../tests/compile/test_compile_board.py).

A method reading `gather([x, y])[0]` waits for the copy of `x`, not `y`. A whole-tensor
reader waits for every copy, including tensors in aggregate inputs and event payloads.
Indexing through a slice, transpose or reshape selects the same source in preparation
and scheduling. Native emission still supports only direct indexing of externals and gathers.

Copies of the same source in one buffer share its [trigger set](../gather/README.md).
In `[x, EventRef(clk, x)]` both copies run on `clk`, so a reader of slot 0 also runs in
`clk_only` and can run unconditionally in `all`. Distinct sources do not share triggers.

When one gather reads another, propagation and initialization both fill the selected slot
before copying from it, regardless of graph ID order. A slot with no runtime writer or
trigger needs no further copies after initialization, so reading a fixed value cannot
remove a consumer's clock guard. See the
[schedule tests](../../../tests/compile/test_lower_schedule.py).

## Run a generated graph

[Build the emitted bundle](../emit/README.md#compile-and-link) with CMake. Use the
[C++ board API](../../../cpp/README.md) in applications. The
[end-to-end tests](../../../tests/compile/test_compile_board.py) send JSON lines to a
native test server. [The BBO example](../../../tests/compile/book_server.cpp) supplies the
C++ type and lets the server reflect its fields. The
[rolling vector test](../../../tests/emit/test_structural_constants_emit.py) indexes a tensor
of `Vec<3>` and calls `RollingVector(x=vectors[1], window=5)`. The input supplies the vector
width, so only the window needs to be specified.
