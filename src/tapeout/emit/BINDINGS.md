# Binding a board

Pass [`check_board`](bindings.py) a registry and a `BoardSpec` with typed IDs and [validated plans](../sort/validation.py). The sorter owns schedule structure and order. Binding checks how the scheduled calls and events relate to actual methods and storage.

`instances` lists graph IDs in construction order. For `{9: ..., 2: ...}`, `init_copies[1]` runs after instance 9 and before instance 2. Copies at the same boundary run in tuple order. An initializer can read an earlier initializer's output, directly or through copies. Copying a compute-only output doesn't make it ready. An element with no producer retains `Value<T>::invalid()`.

`in_place={point: Ref(points, 1)}` makes output `point` write element 1 of the owned buffer `points`. Each element has at most one writer, either an output or a `Copy`. Writers must target whole elements. Reads, exports and copy sources can select fields: `Ref(point, fields=("x",))` resolves to `Ref(points, 1, ("x",))`.

A gather can repeat an output by copying it to another element of the same buffer. For example, `Copy(Ref(point), Ref(points, 0))` copies element 1 to element 0. A copy cannot target its own source element. Multi-element copies require distinct buffers and explicit indices on both operands.

When you export or copy `books[1].bid.price`, the board compiler checks the C++ type of `price` against the registry. It doesn't check unused fields or need a separate header for `bid`. Runtime and template parameter structs must match the registry's field count, even if a new field has a C++ default.

`calls` maps schedule IDs to `Method`, `Fused`, `Copy` or an explicit synthetic `None`. `Fused` binds stateless compute methods of the same map shape in writer-first order. Within the loop, a reader sees the current element of an earlier method's output. After construction, `propagation` runs every compute and copy in order, ignoring guards and skipping handlers. Runtime `entries` contain reachable calls. Each entry clears the externals it tests, and the first clears all externals. `events` binds triggers independently of the payloads handlers read.

A real producer must write the flag its frame tests. A synthetic join can stand in for a producer only if the plan schedules a writer before that frame.

For `ListIn<double, "values">`, bind `Instance.reads["values"]` to a tuple of `Ref`s, possibly empty. Every method sees the same list in that order. An initializer needs every member ready. An event handler reads the current values when its own event fires. Each nonempty list has one table of byte offsets into the board. The compiler checks projected field types and keeps list members on the board even for `EphemeralOut`. See the [list tests](../../../tests/emit/test_list_board.py).

Use `Buffer("F64", 5)` for a vector and `Buffer("F64", (2, 3))` for a column-major matrix. `Ref(matrix)` passes the whole buffer, `Ref(matrix, 2, shape=(2,))` passes its second column, and `Ref(matrix, 2)` selects a scalar. A tensor output never writes directly into a gather. Reading a slice or copying an element keeps the whole tensor alive. An initializer that reads a slice of a gather needs only the selected elements to be ready.

A mapped input can read the transpose of that matrix with `Ref(matrix, 0, shape=(3, 2), strides=(2, 1))`. Strides count elements, not bytes.

For `ListIn<Vector<double>, "tensors">`, use the same tuple of `Ref`s, one per vector. Each table entry includes that member's shape. The C++ compiler checks every entry against the dimensions in the header. See the [tensor list tests](../../../tests/emit/test_tensor_lists.py).

A runtime constant uses an ordinary parameterized initializer. Templated nodes declared with `TAPEOUT_TEMPLATE` and `tapeout::Nttp<T, Name>` bind compile-time template arguments via `Instance.nttp_args`, and stateless `init`-only nodes with `ConstOut<T, Name>` outputs emit `inline constexpr` storage that cannot be placed `in_place`.
A list that reads a `ConstOut` uses a board-local copy. Other readers still use the shared constant.

`dead_params` records eliminated parameter owners. `unique_names` maps aliases to original IDs. Use unsigned 64-bit integers for `instances` keys, `dead_params` entries and `unique_names` values. `check_board` rejects booleans even though Python treats them as `0` and `1`.

`BoundBoard` exposes read-only mappings. Its `access` and `candidates` feed the [storage planner](storage.py). See the [binding tests](../../../tests/emit/test_bindings.py) for sparse IDs, linked events, strided copies and construction dependencies.
