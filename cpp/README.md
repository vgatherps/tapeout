# Run a board from C++

[Build a linked board](../src/tapeout/emit/README.md#compile-and-link) with its node libraries. Compile the generated `catalog.cpp` into your application and link `tapeout_host` and the board target. Building the host requires Boost 1.88+ headers. Running it needs neither the registry nor Python.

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

Pass the [parameter array](../src/tapeout/prep/README.md#runtime-parameter-identity) as JSON text, or omit it for `[]`. Each call creates independent state, so you can run the same board with different parameters. For a shared board, use `Board::load(path, params)` instead. It needs no catalog and keeps the library loaded until it destroys the instance.

Bind once. Handles borrow the board and refer to live storage. Never run an instance concurrently.

A group propagates its selected inputs, not every pending mark. For example, running `{x, a}` leaves a mark on `b` pending. Writes change input storage immediately, so groups don't provide snapshot isolation. Include all inputs whose updates you need for a consistent result, or run `all`.

The host checks scalar versus buffer and compares C++ RTTI names, so `Vec<5>` cannot bind a `Vec<3>` port. Names do not verify layout or guarantee compatibility across builds. Use the same value definitions and a compatible compiler ABI on both sides. Regenerate and rebuild boards and catalogs for `tapeout_board_v2`.

- Use `input<tapeout::Unit>("tick").mark()` for a pulse. Fill `input_buffer<T>(name).values()` and call `mark()` on the buffer handle when ready.
- Read a scalar with `valid_ref()` (null when invalid), or `*output` for always-loadable types. `output_buffer<T>(name).values()` returns a read-only flat span.
- Bind plain values with `output<T>` or `output_buffer<T>` and events with `event<T>` or `event_buffer<T>`. A mismatched binding throws. Only event views have `fired()`. Pass an event view to code expecting a plain view to read just the payload.
- Read event flags before calling `board.cleanup()`. The next mark or group call also performs pending cleanup. A failed group throws without rolling back state.

Use [`Vector` or `Matrix`](include/tapeout/tensor.hpp) to index a flat buffer without copying it. For a column-major buffer with two rows, `tapeout::Matrix<const double, 2> m{p, cols}` takes only the column count after the pointer. `m.col(c)` is contiguous. `m.row(r)` steps by two elements at a time. See the [view tests](tests/tensor_test.cpp).

In a node, write `In<Vector<double, 4>, "x">` without `const`. `In` and `EventIn` make the elements read-only. Use `valid_ref(i)` or `valid_ref(r, c)` to get a pointer or null. Direct reads require an always-loadable element type. `Out` writes the original buffer and leaves untouched elements alone. `invalidate()` marks every element invalid. See the [port tests](tests/tensor_port_test.cpp).

To read several inputs on one port, declare `ListIn<double, "prices"> prices`. Check `prices.is_valid(i)` before adding `prices[i]` to a sum. Pass a [sequence of scalar edges](../src/tapeout/codegen/README.md) from Python. For `ListIn<double, "prices", N>`, Python infers `N` from the count. See [Changes](tests/nodes/lists.hpp) for a node that keeps history for each member.

The C++ port also accepts tensors. `ListIn<Vector<double>, "rows", N>` takes exactly `N` vectors. Each `rows[i]` is an `In<Vector<double>, "rows">` with its own size. You can loop over tensor lists with `for (auto row : rows)`. Both kinds can be empty. See the [list examples](tests/port_test.cpp).

`EventOut<Vector<double, N>, "bar"> bar` writes the same way as `Out`. Call `bar.trigger()` when the vector is ready for downstream event handlers. Ordinary inputs can read the latest values even when `bar` hasn't fired. Cleanup clears the flag and keeps the values.

For a [complete tensor node](../CONTRIBUTING.md#tensor-ports), see the contributor guide. If you use Eigen, include [tapeout/eigen.hpp](include/tapeout/eigen.hpp) to map a view or port without copying it. `tapeout::as_eigen(m.row(r))` preserves the row stride. See the [Eigen tests](tests/eigen_test.cpp).

Register [tensor nodes](tests/nodes/tensors.hpp) like scalar nodes. Use a literal or a template parameter for each input dimension, or leave it dynamic. `In<Matrix<double, R>, "x">` has `R` rows and accepts any column count. Python infers `R` from the input.

An output sized by literals or template parameters needs no extra declaration. For a dynamic output like `Out<Vector<double>, "y">` or a computed one like `Out<Vector<double, 2 * N>, "y">`, name a [Python shape function](../src/tapeout/codegen/README.md#tensor-output-shapes) inside the node:

```cpp
using tapeout_shapes = tapeout::shapes<tapeout::Shape<"y", "my_shapes.repeated">>;
```

List each such output once. On a template node the function supplies every dimension of that output.

Native boards pass whole external tensors, gathers and node outputs directly to tensor inputs. `Out` keeps its own buffer. For trivially constructible, copyable and assignable elements, use `EphemeralOut` to let Tapeout reuse the buffer. One method must fill it or invalidate it on every call. See the [native tensor tests](../tests/emit/test_tensor_board.py) and [storage examples](../tests/emit/test_ephemeral_tensor.py).

`board.name()`, `inputs()`, `outputs()` and `groups()` borrow the [C++20 descriptor](include/tapeout/board_abi.hpp). A port lists its registry type, C++ RTTI name, element count (zero for scalars) and whether the output is an event. Type arguments follow declaration order: a `Grid<Rows, Cols>` with three rows and five columns reports `Grid<3,5>` for both scalars and buffers. Creation and group errors throw `std::runtime_error`. Only the exported symbol names use C linkage.

See the [downstream CMake application](../tests/emit/test_cmake.py) and [library lifetime tests](../tests/emit/test_loader.py).
