# Run a board from C++

[Build a board](../src/tapeout/emit/README.md#compile-and-link) with its node libraries. Link your application to `tapeout_host`. It doesn't need the registry or Python.

```cpp
#include <tapeout/board.hpp>

auto board = tapeout::Board::load(path, params_json);
auto px = board.input<double>("px");
auto alert = board.event<double>("alert");
auto update = board.group("all");

px.set(101.5);
update();
if (alert.fired()) consume(*alert);
```

`load` takes a shared library path. For an ordinary link, compile the generated catalog into the application, link the board targets and use `Board::linked("prices", params_json)` instead. Pass the [parameter array](../src/tapeout/prep/README.md#runtime-parameter-identity) as JSON text, or omit it for `[]`. Each call creates independent state. The board keeps the library loaded until it destroys that state.

Bind once. Handles borrow the board and refer to live storage. Never run an instance concurrently.

The host checks scalar versus buffer and compares C++ RTTI names, so `Vec<5>` cannot bind a `Vec<3>` port. Names do not verify layout or guarantee compatibility across builds. Use the same value definitions and a compatible compiler ABI on both sides. Regenerate and rebuild boards and catalogs for `tapeout_board_v2`.

- Use `input<tapeout::Unit>("tick").mark()` for a pulse. Fill `input_buffer<T>(name).values()` and call `mark()` on the buffer handle when ready.
- Read a scalar with `valid_ref()` (null when invalid), or `*output` for always-loadable types. `output_buffer<T>(name).values()` returns a read-only flat span.
- Bind plain values with `output<T>` or `output_buffer<T>` and events with `event<T>` or `event_buffer<T>`. A mismatched binding throws. Only event views have `fired()`. Pass an event view to code expecting a plain view to read just the payload.
- Read event flags before calling `board.cleanup()`. The next mark or group call also performs pending cleanup. A failed group throws without rolling back state.

`board.name()`, `inputs()`, `outputs()` and `groups()` borrow the [C++20 descriptor](include/tapeout/board_abi.hpp). A port lists its registry type, C++ RTTI name, element count (zero for scalars) and whether the output is an event. Type arguments follow declaration order: a `Matrix<Rows, Cols>` with three rows and five columns reports `Matrix<3,5>` for both scalars and buffers. Creation and group errors throw `std::runtime_error`. Only the exported symbol names use C linkage.

See the [downstream CMake application](../tests/emit/test_cmake.py) and [library lifetime tests](../tests/emit/test_loader.py).
