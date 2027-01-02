# Run a board from C++

[Build a linked board](../src/tapeout/emit/README.md#compile-and-link) with its node libraries. Compile the generated `catalog.cpp` into your application and link `tapeout_host` and the board target. Running it needs neither the registry nor Python.

```cpp
#include <tapeout/board.hpp>

auto board = tapeout::Board::linked("prices", params);
auto px = board.input<double>("px");
auto alert = board.event<double>("alert");
auto update = board.group("all");

px.set(101.5);
update();
if (alert.fired()) consume(*alert);
```

Pass the [parameter array](../src/tapeout/prep/README.md#runtime-parameter-identity) as JSON text, or omit it for `[]`. Each call creates independent state, so you can run the same board with different parameters.

Use JSON objects for [parameter structs](tests/nodes/params.hpp) and arrays for vectors and fixed arrays. You can omit an optional field or set it to `null`. If a value is invalid, loading reports its path, for example `node 4[1].range: expected 2 elements, got 1`.

For a shared board, use `Board::load(path, params)` without a catalog. A filename such as `prices.so` refers to the current working directory. The library stays loaded until the last board using it is destroyed.

Bind once. Handles borrow the board and refer to live storage. Never run an instance concurrently.

Compiled and [slow groups](../src/tapeout/emit/README.md#execution-and-storage) share the same state and cleanup rules. If you use the descriptor directly, pass `group.target` to `group.run`. The target of a slow group is a record owned by the board, not the board pointer.

A group propagates its selected inputs, not every pending mark. For example, running `{x, a}` leaves a mark on `b` pending. Writes change input storage immediately, so groups don't provide snapshot isolation. Include all inputs whose updates you need for a consistent result, or run `all`.

The host checks scalar versus buffer and compares the element's C++ RTTI name, size and alignment. It rejects `Vec<5>` for a `Vec<3>` port and catches an added field if it changes the size. Port values must have the same layout: the host can't detect reordered fields with the same size and alignment. To print a port name, use `std::cout << std::string_view(port.name)`.

On Linux the host and board can use different compilers and C++ standard libraries, but [on macOS use Clang for both](../CONTRIBUTING.md#build-and-test) because a GCC host can lose error messages. Ports of standard library types such as `std::array` don't bind across libc++ and libstdc++ because their RTTI names differ. Across these libraries, port structs must not contain standard library types. Members such as `std::string_view` and `std::tuple` can pass the binding check but have different layouts.

After updating Tapeout, regenerate boards (`tapeout_board_v4`) and catalogs (`tapeout_boards_v4`) and rebuild node libraries, boards and hosts.

- Use `input<tapeout::Unit>("tick").mark()` for a pulse. For each buffer update, call `values()` again on the input handle, fill the span and call `mark()`.
- Read a scalar with `valid_ref()` (null when invalid), or `*output` for always-loadable types. `output_buffer<T>(name).values()` returns a read-only flat span.
- Bind plain values with `output<T>` or `output_buffer<T>` and events with `event<T>` or `event_buffer<T>`. A mismatched binding throws. Only event views have `fired()`. Pass an event view to code expecting a plain view to read just the payload.
- Read event results before touching inputs. `set()`, `mark()` and even asking for a writable span with `values()` clear the last run's flags and run any pending [node cleanups](../CONTRIBUTING.md#cleanup). So do `board.cleanup()` and the next group call. A failed group throws without rolling back state.

Use [`Vector` or `Matrix`](include/tapeout/tensor.hpp) to index a flat buffer without copying it. For a column-major buffer with two rows, `tapeout::Matrix<const double, 2> m{p, cols}` takes only the column count after the pointer. `m.col(c)` is contiguous. `m.row(r)` steps by two elements at a time. See the [view tests](tests/tensor_test.cpp).

For matrix parameters, include [`tapeout/param_matrix.hpp`](include/tapeout/param_matrix.hpp). `ParamMatrix<double>` and `ParamMatrix<float>` own column-major storage. Pass rows in JSON, for example `[[1, 2, 3], [4, 5, 6]]` for a 2-by-3 matrix. Every row needs the same length. `[]` is 0-by-0. Call `weights->view()` in `init` for a read-only `Matrix` view. Copy the matrix itself if you need it after `init`.

In a node, write `In<Vector<double, 4>, "x">` without `const`. `In` and `EventIn` make the elements read-only. Use `valid_ref(i)` or `valid_ref(r, c)` to get a pointer or null. Direct reads require an always-loadable element type. `Out` writes the original buffer and leaves untouched elements alone. `invalidate()` marks every element invalid. See the [port tests](tests/tensor_port_test.cpp).

Use [`ListIn` for a list of scalars, vectors or matrices](../CONTRIBUTING.md#lists-of-inputs). Pass a [sequence of edges](../src/tapeout/codegen/README.md) from Python. Lists can be empty. See [Changes](tests/nodes/lists.hpp) for a node that keeps history for each member and the [port tests](tests/port_test.cpp) for validity checks.

`EventOut<Vector<double, N>, "bar"> bar` writes the same way as `Out`. Call `bar.trigger()` when the vector is ready for downstream event handlers. Ordinary inputs can read the latest values even when `bar` hasn't fired. Cleanup clears the flag and keeps the values.

For a [complete tensor node](../CONTRIBUTING.md#tensor-ports), see the contributor guide. If you use Eigen, include [tapeout/eigen.hpp](include/tapeout/eigen.hpp) to map a view or port without copying it. `tapeout::as_eigen(m.row(r))` preserves the row stride. See the [Eigen tests](tests/eigen_test.cpp).

If each element can run independently, write a scalar node and [call `.map()` from Python](../src/tapeout/codegen/README.md#mapping-a-scalar-node). The board constructs an array of states in place and calls the scalar method in a loop. Neither the state nor the tensor elements need a move constructor.

Register [tensor nodes](tests/nodes/tensors.hpp) like scalar nodes. Use a literal or a template parameter for each input dimension, or leave it dynamic. `In<Matrix<double, R>, "x">` has `R` rows and accepts any column count. Python infers `R` from the input.

An output sized by literals or template parameters needs no extra declaration. For a dynamic output like `Out<Vector<double>, "y">` or a computed one like `Out<Vector<double, 2 * N>, "y">`, name a [Python shape function](../src/tapeout/codegen/README.md#tensor-output-shapes) inside the node:

```cpp
using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "my_shapes.repeated">>;
```

List each such output once. On a template node the function supplies every dimension of that output.

Native boards pass whole external tensors, gathers and node outputs directly to tensor inputs. `Out` keeps its own buffer. For trivially constructible, copyable and assignable elements, use `EphemeralOut` to let Tapeout reuse the buffer. One method must fill it or invalidate it on every call. See the [native tensor tests](../tests/emit/test_tensor_board.py) and [storage examples](../tests/emit/test_ephemeral_tensor.py).

`board.name()`, `inputs()`, `outputs()` and `groups()` borrow the [C++20 descriptor](include/tapeout/board_abi.hpp). A port lists its registry type, C++ RTTI name, element size and alignment, element count (zero for scalars) and whether the output is an event. Type arguments follow declaration order: a `Grid<Rows, Cols>` with three rows and five columns reports `Grid<3,5>` for both scalars and buffers. Creation and group errors throw `std::runtime_error`. Only the exported symbol names use C linkage.

See the [downstream CMake application](../tests/emit/test_cmake.py) and [library lifetime tests](../tests/emit/test_loader.py).

## Run a graph without compiling a board

[Build an interpreter library](../CONTRIBUTING.md#building-a-node-library-in-another-project)
once for your nodes. Pass the JSON text from [`plan_board`](../src/tapeout/compile/README.md)
and the same parameter array you use with a compiled board:

```cpp
auto board = tapeout::Board::interpret(library_path, plan_text, params);
auto px = board.input<double>("px");
auto update = board.group("all");
px.set(101.5);
update();
```

Use plans from a trusted source. Python validates the graph. The loader checks the registry
contracts against the library, constructs the nodes and propagates their initial values.
A missing template specialization is a load error. `ConstantF32` and `ConstantF64` accept
any literal without a separate registration. Regenerate plans when you change the registry.

All groups run through the same tables as slow groups on compiled boards. Events and
cleanup follow the rules above. The arena must fit in 4 GiB.

Tensor ports and lists use the same views as on a compiled board. Mapped nodes keep
one state per element and accept shared or per-element parameters. A `map_expr` runs
all its methods for one element before starting the next, in column-major order.
If a method throws, earlier writes remain visible and later elements keep their
previous values.

To run a plan from the command line, use
`tapeout_server --interpret LIBRARY PLAN [PARAMS_FILE]`. See the
[interpreter tests](../tests/emit/test_interpreter.py).
