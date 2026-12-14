# Binding a board

[`BoardSpec` and `check_board`](bindings.py) connect sorted plans to registered methods and storage. The caller supplies the plans and the gather destinations. Binding never sorts, computes reachability or merges identical instances.

- `instances` maps original graph IDs to `Instance` or `StructuralConstant`, in construction order. For `{9: ..., 2: ...}`, `OutputRef(9, "output")` names the first instance's output. `init_copies[1]` runs after 9 and before 2. A copy needed by an initializer must be scheduled at an earlier boundary or earlier in that boundary's tuple.
- Runtime constants use an ordinary parameterized initializer. `dead_params` records eliminated parameter owners; `unique_names` maps aliases to original IDs. `StructuralConstant("F32", 0.5)` or `StructuralConstant("F64", 0.5)` has one immutable `output` and no parameter or scheduled method.
- `BufferRef` names owned storage. In `aliases`, a real output can write directly to a buffer element or field; a `ViewRef` projects another location without claiming it. `events` binds triggers independently of payload reads.
- `calls` maps schedule IDs to `Method`, `Copy` or an explicit synthetic `None`. `propagation` is the complete sorted plan. After construction, run every compute and copy in this order, ignoring guards and skipping handlers. Runtime `entries` contain only reachable calls, even in the first group that clears all externals.

`BoundBoard.resolve` follows projections to physical storage. `access` and `candidates` supply the [storage planner](storage.py) with output accesses, flag writers and unexposed complete-overwrite values. See [binding tests](../../../tests/emit/test_bindings.py) for sparse IDs, linked events, strided copies and construction dependencies.
