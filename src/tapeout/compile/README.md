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
  ▼  BoardSpec
  ├─ lower_board()   → check_board() → validated BoardSpec
  └─ compile_board() → emit_board()  → C++20 source bundle + linker export files
```

## Entry Points

- **`compile_board(graph, registry, ...)`**: Compiles a `Graph` or `GraphSnapshot` directly to
  the C++20 source bundle returned by `emit_board`.
- `plan_board(graph, registry, name="board")` returns JSON for
  [`Board::interpret`](../../../cpp/README.md#run-a-graph-without-compiling-a-board).
  Pass `export_params_json(graph)` separately. Every group runs as a slow group,
  regardless of the graph's `slow` settings. Plans support scalar and tensor ports,
  fields, lists, gathers, mapped nodes and `map_expr`.
- **`lower_board(graph, registry, ...)`**: Stops at a `check_board`-validated `BoardSpec`.
- **`lower_schedule(prepared, gather_plan=None, ...)`**: Lowers a `PreparedGraph` into an
  `ExecutionGraph`, construction order, `init_copies`, and sorted entry plans.
- **`export_params(source, ...)`** returns a list of records you can
  [edit by name](../prep/README.md#runtime-parameter-identity) before loading a board.
- **`export_params_json(source, ...)`**: Serializes bound `NodeCall.params` from a live `Graph`
  or `GraphSnapshot` (pre- or post-DCE) into the RFC-8259 JSON array expected by
  `tapeout::abi::Descriptor::create` in `<tapeout/board_abi.hpp>`. `tapeout.ir.encode_wire_value` converts one parameter value
  to the same JSON-ready form. A `tapeout.ir.DecodedParamStruct` keeps its original field names
  even inside a dataclass or Pydantic model. For example, `{"bounds": {"min": 1}}` stays
  unchanged after `load_graph_json(graph.to_json())`.

Registered `ConstOut` nodes (such as `tapeout::ConstantF64` and `tapeout::ConstantF32`) fix outputs at compile time as `inline constexpr` storage. A board can expose them directly or copy them into a gather before a consumer initializes, with no runtime assignment. See the [gather test](../../../tests/compile/test_compile_board.py).

Use `ListIn<double, "values">` to read unrelated scalars without gathering them into a vector. For example, `ListSum(values=[a, x[1], book.price, a])` reads `a` twice. The [list tests](../../../tests/emit/test_list_board.py) also cover empty lists and event handlers.

`ConcatTensors(tensors=[x, m[:, 1]])` reads a vector and a matrix column in place.
Each member of a [tensor list](../../../tests/emit/test_list_board.py) follows the
same contiguity rules as a single input.

To run a scalar node on every element of a vector or matrix, set `NodeCall.map_shape`
to the result shape. Put at least one input in `tensor_inputs` or `tensor_events`.
Tensor inputs need the same rank. A size-1 axis repeats to match the result;
all other sizes must match. Elements share scalar inputs and scalar events.
Parameters are shared unless wrapped in [`per_element`](../codegen/README.md#mapping-a-scalar-node).
Each output is one tensor of the result shape. The compiler
schedules each method once, regardless of the element count. When any input to
`compute` changes, it runs for every element. For example, updating only `x` in
`gather([x, y])` also runs `compute` for `y`. With separate scalar nodes, only the
node reading `x` would run. Update history in an event handler so it advances
only when a new sample arrives.
See the [mapped board tests](../../../tests/emit/test_mapped_board.py).

The compiler schedules the full-shape operations of a [`map_expr`](../codegen/README.md#operators-on-tensors)
as one call. It waits for all their inputs and runs the writers before their readers.
A reader waits for the loop but keeps the events of the particular results it reads.
This also applies to copies into gathers and to subsequent loops.
When splitting generated functions, the sorter counts each method in the loop once,
regardless of the number of elements.

Native nodes can read a whole external tensor, gather or node output without a copy.
For example, `DotTensor(a=x, b=RollingTensor(x=x, window=100))` reads the current
vector and its rolling sum. The vector length fixes the C++ node type. The window is
a [runtime parameter](../prep/README.md#runtime-parameter-identity) you can change
when creating the board. The [tensor board tests](../../../tests/emit/test_tensor_board.py)
cover fixed and dynamic input dimensions. Output sizes come from the C++ declarations
or a [Python shape function](../codegen/README.md#tensor-output-shapes) at graph construction.

Native tensor inputs and exports can also use views that occupy consecutive elements in
column-major order. For a 3-by-4 matrix `c`, `Sum(x=c[:, 1])` reads the second
column in place and `c.reshape(12)` exposes the same storage as a vector.
`c[1, :]` and `c.T` don't have that order. A mapped node (`.map()` or a tensor
operator) can read dense slices and transposes in place if each axis has a fixed
non-negative storage step.
For views such as `c.T.reshape(12)`, gather the elements or use a node to reorder them.
Use `c.view[...]` to check a slice when building the graph. For example,
`c.T.view[0, :]` reads the first column of `c` in place, while `c.T.view[:, 0]`
raises `ValueError` because the first row of `c` is spread across columns.
On a lazy gather `x`, even `x.view[::2]` works: the selected elements form
their own packed gather. Slices such as `x[:2]` read the gather of all of `x`.

`Tensor.hstack` and `Tensor.vstack` add one graph node when the stack is
materialized. Indexing a stack selects the original element. For a dense input,
the index node gets the namespace tags in effect when you select it.
Stacking slices and gathering the same elements by hand share one buffer.
`Tensor.hstack([x, y])` copies two input vectors in two loops. Each loop copies
elements at a fixed forward step from one input or node output to slots at a fixed step.
For example, `Tensor.vstack([x, y, z])` copies each vector into every third slot
of the matrix. The compiler can copy a matrix by rows to reduce the number of loops,
but keeps long contiguous copies and copies of whole columns.
Copies from another gather stay separate because each source slot
can have its own writer.

A method reading `gather([x, y])[0]` or `gather([x, y])[:1]` waits for the copy of `x`,
not `y`. Updating `y` alone won't run it. A whole-tensor reader waits for every copy,
including tensors in aggregate inputs and event payloads.
A scalar index through a slice, transpose or reshape selects the same physical element
in scheduling and native code, including fields of that element. Two slots containing
the same value still have distinct addresses. Construction waits for every producer in
the gather, even when a runtime method reads only one slot.

[Repeated copies](../gather/README.md) wait for the same writers. If an event handler
writes `last` on `tick`, copies of `last` and a reader that depends only on those
copies run under `tick`. Give the reader a second, independent writer and it runs
at the root of `all`. In a group restricted to `tick`, only the first writer remains,
so the reader runs under `tick` again. The [sorter](../sort/README.md) determines
placement from the dependencies in each entry.

A group propagates its selected inputs, including every downstream copy of each
updated value. Both `{x, a}` and `{x, b}` update all copies of `x`, even slots
that only the other group's handlers read. Other pending marks wait for a group
that includes them. Input writes are immediate, so groups don't provide snapshot
isolation. Include the inputs whose updates you need, or run `all`.
See the [overlapping groups test](../../../tests/compile/test_compile_board.py).

If you have many groups that rarely run, use `graph.add_trigger_group("prices", [px], slow=True)`
to generate less C++ code. The board reads a table of operations instead of calling a
function compiled for that group, so the group runs more slowly. Floating-point results
can differ slightly, because the compiler can't optimize across nodes in a slow group.
Use `graph.set_all_group_slow()` for the default `all` group and
`graph.set_all_group_slow(False)` to undo it. To try this for every group, including `all`,
pass `groups_cold=True` to `compile_board`, `lower_board`, or `lower_schedule`.

When one gather reads another, propagation and initialization both fill the selected slot
before copying from it, regardless of graph ID order. A slot with a fixed value
needs no more copies after initialization. Reading it alongside `last` therefore
keeps a consumer under `tick`. See the
[schedule tests](../../../tests/compile/test_lower_schedule.py).

## Run a generated graph

[Build the emitted bundle](../emit/README.md#compile-and-link) with CMake. Use the
[C++ board API](../../../cpp/README.md) in applications. The
[end-to-end tests](../../../tests/compile/test_compile_board.py) send JSON lines to a
native test server. [The BBO example](../../../tests/compile/book_server.cpp) supplies the
C++ type and lets the server reflect its fields.
