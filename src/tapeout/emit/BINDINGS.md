# Binding a board

[`BoardSpec` and `check_board`](bindings.py) connect sorted plans to registered methods and storage. The caller supplies the plans and the gather destinations. Binding never sorts, computes reachability or merges identical instances.

- `instances` maps original graph IDs to `Instance` or `StructuralConstant` in DAG order. For `{9: ..., 2: ...}`, `OutputRef(9, "output")` names the first instance's output. `init_copies[1]` runs after 9 and before 2. Copies at a boundary run in tuple order before that initializer. An owned element or field with no producer retains `Value<T>::invalid()`; a declared dependency must be ready before the initializer reads it.
- Runtime constants use an ordinary parameterized initializer. `dead_params` records eliminated parameter owners; `unique_names` maps aliases to original IDs. `StructuralConstant("F32", 0.5)` or `StructuralConstant("F64", 0.5)` has one immutable `output` and no parameter or scheduled method.
- `BufferRef` names owned storage. In `aliases`, a real output can write directly to a buffer element or field; a `ViewRef` projects another location without claiming it. `events` binds triggers independently of payload reads; each event needs its own trigger.
- A `Copy` with `count > 1` must index both operands explicitly, so a scalar output or single-element view never reaches neighboring elements. Graph, buffer, view, call and event IDs are unsigned 64-bit integers; `True` never selects ID 1.
- `calls` maps schedule IDs to `Method`, `Copy` or an explicit synthetic `None`. `propagation` is the complete sorted plan. After construction, run every compute and copy in this order, ignoring guards and skipping handlers. Runtime `entries` contain only reachable calls, even in the first group that clears all externals.

Binding checks plan structure only as far as it needs: no nested external or self-nested frames, no event that is both external and internal, and the same handler role in every plan. The [sorter](../sort/validation.py) owns full plan validation.

`BoundBoard.resolve` follows projections to physical storage. Its mappings are read-only. `access` and `candidates` supply the [storage planner](storage.py) with output accesses, flag writers and unexposed complete-overwrite values. See [binding tests](../../../tests/emit/test_bindings.py) for sparse IDs, linked events, strided copies and construction dependencies.
