# Generate a board

## Compile and link

To link a board into a C++ application, start with the [node library](../../../CONTRIBUTING.md#building-a-node-library-in-another-project) that produced your Python bindings. Keep registration and out-of-line methods in separate `.cpp` files. `tapeout_add_node_library` builds a position-independent static archive. Only the registry dumper links the whole archive. The board links it normally, so it can use the methods without pulling in registration code.

Load the library's JSON with `tapeout.registry.load_registry_schema`. Given that `registry` and your Python `graph`, write the board and catalog before configuring the application:

```python
from pathlib import Path

from tapeout.compile import compile_board, export_params_json
from tapeout.emit import emit_catalog

directory = Path("generated/prices")
directory.mkdir(parents=True, exist_ok=True)
files = compile_board(graph, registry, name="prices", shared=False)
for filename, text in files.items():
    (directory / filename).write_text(text)
Path("catalog.cpp").write_text(emit_catalog(["prices"]))
params = export_params_json(graph)
```

After `add_subdirectory(tapeout)` and the definition of `my_nodes`, link the application as follows.

```cmake
tapeout_add_board(prices DIRECTORY generated/prices NODES my_nodes)
add_executable(host main.cpp catalog.cpp)
target_link_libraries(host PRIVATE tapeout_host prices)
```

Pass the JSON text `params` to [`tapeout::Board::linked("prices", params)`](../../../cpp/README.md). For several boards, give each a distinct name and directory, list all names in one catalog and link all board targets. To load a shared library instead, omit `shared=False` (the default is shared) and use `Board::load(path, params)` without a catalog.

If the same project builds the registry, configure first with the board targets disabled, build `my_nodes_generate`, emit the board, then reconfigure with the boards enabled. For incremental builds, write only files whose contents changed, as in the [downstream project test](../../../tests/emit/test_cmake.py).

`DIRECTORY` is absolute or relative to the caller's source directory. Omit `NODES` if the board needs no node libraries. CMake reads the library type and source list from `board.cmake`. After regenerating a board, rebuild as usual. Old chunk files in the directory are ignored.

If you already have a `BoardSpec`, [`emit_board(registry, spec, name="prices")`](board.py) returns the same kind of bundle: C++20 sources, linker export files and a `board.cmake` manifest. [Binding a board](BINDINGS.md) covers construction order, propagation and runtime groups.

Register `tapeout::RuntimeConstantF32` or `tapeout::RuntimeConstantF64` from `<tapeout/constant.hpp>` for a `value` parameter and an `output` initialized at creation. Register `tapeout::ConstantF32<0.0f>`, `tapeout::ConstantF64<0.0>`, or any templated node declared with `TAPEOUT_TEMPLATE` / `tapeout::Nttp<T, Name>` and `tapeout::ConstOut<T, Name>` to fix values at code generation with no runtime parameter or mutable board storage.

Use `value` for one shared parameter, even if the value is an array. For a mapped node, use `values` instead to set each element separately. Match the result shape after broadcasting: `{"node_id":9,"values":[[1,2,3],[4,5,6]]}` initializes a 2-by-3 map. You can switch between shared and per-element values without rebuilding. See [parameter loading](../../../cpp/README.md) for optional fields and fixed arrays.

Name parameters you intend to [edit by name](../prep/README.md#runtime-parameter-identity) before compiling. `.unique_name("limit")` adds the selector to `create.cpp`, so adding or changing a name requires a rebuild.

### Manual builds

Use the same compiler, target and include roots for the whole bundle and any out-of-line methods. Use `-std=c++20 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fno-lto`. For [reorderable float math](../../../CONTRIBUTING.md#reorderable-float-math), add `-fno-signed-zeros` with Clang or `-fopenmp-simd -DTAPEOUT_OPENMP_SIMD` with GCC. Add the Tapeout, node and nlohmann/json include roots with `-I`. Generated sibling headers use quoted includes. Compile `create.cpp` at `-O0` and all other sources at `-O2`, including `init.cpp` so its copies of node methods are optimized too. The chunk files can compile in parallel. `chunks_per_tu` defaults to 16. See the [supported compilers](../../../CONTRIBUTING.md#build-and-test).

Every node and graph value type used by the board needs a `cpp_header` relative to an include root. Even arithmetic graph values need the header that provides `ValueSpec`. Use public C++ names or aliases for `cpp_type`, not template expressions. If a node header only forward-declares a parameter struct, supply its defining header in `cpp_header`. The board checks nested field types against the registry at compile time. See the [native registry checks](../../../tests/emit/test_registry.py).

Generated boards do not need reflect-cpp. Tests that dump a registry do: [configure CMake](../../../CONTRIBUTING.md#build-and-test) or set `TAPEOUT_REFLECTCPP_INCLUDE` to the directory containing `rfl/field_names_t.hpp`.

- For a shared library, use `-Wl,-exported_symbols_list,exports.list` on macOS or `-Wl,--version-script=exports.map` on ELF. With GCC 15 or 16 on macOS, also pass `-nodefaultexport` when linking to avoid exporting GCC runtime helpers. When supported, compile with `-fno-gnu-unique` so a library can unload. Look up `tapeout_board_v4` after loading.
- For an ordinary link, pass `shared=False` and distinct board names. Compile the source from `emit_catalog(names)` once and link it with the boards. Find each descriptor by name in `tapeout_boards_v4`.

With Apple Clang and AddressSanitizer, compile shared objects with `-fsanitize-address-use-odr-indicator`. This lets ASan distinguish identically named descriptors in separate `RTLD_LOCAL` libraries.

[C++ applications](../../../cpp/README.md) can use `tapeout::Board` or the [C++20 descriptor](../../../cpp/include/tapeout/board_abi.hpp) directly. On Linux the host and board can use different compilers and C++ standard libraries, but [on macOS use Clang for both](../../../CONTRIBUTING.md#build-and-test) because a GCC host can lose error messages. They must share a C runtime and agree on port value layouts. Create each instance with a JSON array, for example `[{"node_id":9,"value":10}]` or `[]` without parameters. Use the original graph ID or an explicit `unique_name` selector. Supply each live parameter once. Known eliminated parameters are ignored; unknown IDs and structural overrides are errors. See [creation tests](../../../tests/emit/test_abi.py).

Bind handles once. `input`, `output` and `group` return all-null handles for a null board or an out-of-range index. `cleanup` and group handles require a live board. If you use the descriptor directly, pass the address of a `char*` to `create`, bind `auto group = descriptor.group(board, i)`, call `group.run(group.target)` and release error messages from `create` and `run` with that descriptor's `free_error` before unloading. `tapeout::Board` does this for you and throws `std::runtime_error`.

Call `input.finish_cleanup()` before writing to `input.data`, then call `input.mark()` and run a group. Read outputs and event flags before cleanup. Cleanup calls the [cleanup method](../../../CONTRIBUTING.md#cleanup) of each node that ran in that group. The next mark or group also finishes pending cleanup. If a group throws, its flags are still pending and state changes are not rolled back. Do not run an instance concurrently or retain its handles after destruction. Destroy all instances before unloading.

Use `board.output_buffer<double>("square").values()` to read an `F64` tensor or contiguous slice in column-major order. A one-element slice still uses `output_buffer`; `output<double>` reads a scalar element. For a tensor event, bind `auto bar = board.event_buffer<double>("bar")`. Read `bar.fired()` before cleanup. `bar.values()` keeps the latest values after cleanup. The [tensor board tests](../../../tests/emit/test_tensor_board.py) also show how to sample a slice on a separate trigger.

Calls to native tensor ports include the graph's exact dimensions, for example `tapeout::In<tapeout::Vector<double, 5>, "x">{ptr}`. A node that declares `Vector<double>` reads `5` from `size()`. A node that declares `Vector<double, 4>` fails to compile.

For a [mapped scalar node](../../../tests/emit/test_mapped_board.py), the board calls the original scalar method in a loop over the tensor. Each element has its own state and runs `init` with its own inputs. One event fires the handler for every element, in column-major order. If an initializer throws, the board destroys only the states it finished constructing, in reverse order.

Mapped inputs can read slices and transposes in place when each axis has a fixed step. Native tensor ports and exports require consecutive elements in column-major order.

In a `map_expr` loop, an `EphemeralOut` used only by the same loop needs just one scalar per iteration. Exports, copy sources, values read elsewhere and ordinary `Out` ports keep their tensor storage.

For outputs with a [shape function](../codegen/README.md#tensor-output-shapes), the board allocates the number of elements recorded in the graph.

For a [prebuilt node library](../../../cpp/README.md#run-a-graph-without-compiling-a-board),
[`emit_plan`](interpret.py) writes the [same program](program.py) as `slow.cpp`, with
symbolic references instead of byte offsets. The library supplies sizes and alignments.
Groups share scratch slots. Construction gets separate storage until propagation finishes.

## Execution and storage

For a `BoardSpec`, set `slow=True` on an `Entry` to run that group from the tables in `slow.cpp` instead of generating chunk functions. Slow groups use the same tensor views and `ListIn` tables as compiled groups. A `map_expr` runs all its methods for one element before moving to the next, using one scalar scratch slot for each loop-local value. See the [mixed board tests](../../../tests/emit/test_slow.py).

The sorter counts work across event frames and marks chunk boundaries with `CutContinuation`. [`plan_storage`](storage.py) keeps a frame that fits in one chunk as an `if` block. The group function tests longer frames and calls chunks in order, passing the board pointer to each one. Neither cuts nor event nesting add stack frames. Every writer of a flag must precede its first test. `chunks_per_tu` changes file grouping only.

One method owns each `EphemeralOut`. For a scalar, call `set`, `emplace` or `invalidate` exactly once on normal return. For a tensor, write every element or call `invalidate()`. Never read unwritten elements or retain a reference after the call. `Out` and conditional `EventOut` payloads stay on the board. A trigger can have several writers; firing proves only the conditions common to all of them.

[Rendering](render.py) keeps exposed values, [list members](BINDINGS.md) and any output that can be read before its writer on the board. A list that reads a compile-time constant gets a copy on the board. Other temporary outputs use scratch if they cross a chunk boundary. Within one chunk, scalars stay local. A tensor stays local only if it has at most 64 elements of a built-in arithmetic type or a standard integer alias such as `std::int64_t`. Larger tensors and tensors of structs use scratch.

The board stores tensor elements and mapped node states in typed arrays. It constructs each element in place, so values and states need not be movable. Compiler-owned tensor buffers of 32 bytes or more start on at least a 32-byte boundary. Don't assume that alignment inside a node: a slice or matrix column can start partway through a buffer, so Eigen maps remain unaligned.

The board places values and node states in order of first use, visiting compiled named groups before compiled `all`, then slow groups. Each call visits its inputs, state and outputs in that order. Nodes still initialize in construction order and are destroyed in reverse. Cleanup clears consecutive flags together and leaves other groups' pending marks alone.

A node with a [cleanup method](../../../CONTRIBUTING.md#cleanup) runs it once per update, even if several handlers ran. Cleanup skips idle nodes. `chunks_per_tu` also limits how many groups of 64 cleanup methods share a source file. See the [cleanup tests](../../../tests/emit/test_cleanup_board.py).

For compiled groups, the compiler chooses the smaller of mixed and type-grouped scratch layouts. Slow groups use the same scratch area, even for values that would be local in a compiled group. They share one layout with enough slots of each type for the busiest group. Slow groups read constants from a board copy, like lists. Construction uses separate heap storage. Use `reuse=False` for comparison.

See [construction](../../../tests/emit/test_construction.py), [group execution and scratch reuse](../../../tests/emit/test_execution.py), [storage planning](../../../tests/emit/test_storage.py), [native lifetimes](../../../tests/emit/test_native.py) and [loading](../../../tests/emit/test_loader.py).
