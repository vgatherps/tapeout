# Contributing

## Build and test

Needs CMake 3.24 or newer, Ninja, a C++20 Clang (Apple clang 17 and LLVM 21 are the tested ones),
nlohmann_json and doctest. With Homebrew: `brew install nlohmann-json doctest`.

Boards also build with GCC 13, tested on Linux. On macOS use Clang: GCC 13 exports extra runtime
symbols from shared boards, and its exceptions crash with Apple's current linker. Some C++ tests
expect Clang's error messages, so run those with Clang.

To test a node rule, add a bad node and its expected message to
[node_rules.cpp](cpp/tests/compile_fail/node_rules.cpp). One Clang compile checks all of them.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Add `-DTAPEOUT_SANITIZE=ON` to the configure line to build the tests with AddressSanitizer and
UndefinedBehaviorSanitizer.
CMake fetches [reflect-cpp](https://github.com/munich-data-engineering/reflect-cpp) headers for
registration. The C++ tests also fetch Eigen 3.4.0. For offline builds set
`-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP=/path/to/reflect-cpp` and
`-DFETCHCONTENT_SOURCE_DIR_EIGEN=/path/to/eigen-3.4.0`.

After configuring CMake, `pytest tests/emit` compiles generated boards with `CXX` (default `clang++`)
and `CXXFLAGS`. Add the include path for `nlohmann/json.hpp` to `CXXFLAGS` if needed. Set
`TAPEOUT_REFLECTCPP_INCLUDE`, `FETCHCONTENT_SOURCE_DIR_REFLECTCPP`, or `TAPEOUT_BUILD_DIR` if
reflect-cpp headers are not under `build/_deps/reflectcpp-src/include`.
Tests use the checked-in example registry by default. To use a fresh dump, run
`build/cpp/tests/dump_test_registry > build/nodes.json`
and set `TAPEOUT_TEST_REGISTRY=build/nodes.json`.
Set `TAPEOUT_TEST_BACKEND=slow` to run board tests with table-driven groups, except where a test chooses its own group modes.

## Building a node library in another project

Add Tapeout before the directory that defines your nodes. Tapeout's own tests are on by default
only in a top-level build. Only `TAPEOUT_BUILD_TESTS` needs doctest. A registry-only build
with tests off doesn't need Python.

```cmake
add_subdirectory(tapeout)
tapeout_add_node_library(
    TARGET my_nodes
    SOURCES nodes/basic.cpp nodes/structs.cpp
    REGISTRY generated/nodes.json
    PYTHON_MODULE generated/my_nodes.py)
target_include_directories(my_nodes PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
```

`my_nodes` is a position-independent static library. The default build (or `--target my_nodes_generate`)
links the whole archive into a dump program and writes the v2 registry and Python module.
Output paths are absolute or relative to the calling directory's build directory. Omit
`PYTHON_MODULE` for a registry-only build. Otherwise, set `Python3_EXECUTABLE` to a Python 3.12+
interpreter with the dependencies in `pyproject.toml`. The generator runs from this checkout.

To [run graphs without compiling a board](cpp/README.md#run-a-graph-without-compiling-a-board),
add `INTERPRETER my_nodes_interp` to `tapeout_add_node_library`. This builds a shared library
from the same sources, including any out-of-line methods. `Register` includes each concrete
node. For a template, keep `RegisterFamily` and register each specialization the interpreter
needs in the same source file:

```cpp
static const tapeout::RegisterInstance<lib::SampleSum<3>> sum3{};
```

`RegisterInstance` doesn't change the registry or the compiled board.

## Declaring and registering C++ nodes

Include `<tapeout/node.hpp>` in the public header. Inside a node, list its methods in call-table order:

```cpp
using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Counter, init),
                                         TAPEOUT_METHOD(event, Counter, on_increment),
                                         TAPEOUT_METHOD(event, Counter, on_reset)>;
```

The registry's `methods` array and `Counter::tapeout_methods::pointer<I>` use that same order. For an
overload, supply the exact pointer type with `TAPEOUT_OVERLOAD(kind, Owner, member, Signature)`.
See the [overloaded node](cpp/tests/nodes/overloads.hpp) and [registry tests](cpp/tests/registry_test.cpp).

At global scope in the header, declare each node, custom value and parameter struct once. Use a public
alias for a template specialization. For a value, list only the fields Python may project, in any
order. Omit the list to keep the value opaque. For a parameter struct, name its defining header.
Registration reads every field in declaration order. Use an aggregate without bases. Declare each
[nested parameter struct](cpp/tests/nodes/params.hpp) with `TAPEOUT_TYPE`. See the
[integer graph value](cpp/tests/nodes/count.hpp) for `ValueSpec` and `TAPEOUT_TYPE`.

`Param<T, "name">` accepts `double`, `float`, `std::int64_t`, `std::uint64_t`, 64-bit `std::size_t`,
`bool`, `std::string`, parameter structs, `std::vector<T>`, `std::array<T, N>` with `N > 0`,
and [`tapeout::ParamMatrix<double>` or `tapeout::ParamMatrix<float>`](cpp/README.md).
Fields and elements can use any of those types or `std::optional<T>`. A missing optional field
or JSON `null` means `std::nullopt`, regardless of the C++ member initializer. Don't wrap a whole
port or another optional in `std::optional`.

```cpp
TAPEOUT_TYPE(tapeout_test::Counter, "nodes/basic.hpp");
TAPEOUT_TYPE(tapeout_test::ConstantInit, "nodes/basic.hpp");
```

In a [registration source file](cpp/tests/nodes/basic.cpp), include `<tapeout/registry.hpp>` and
instantiate `tapeout::Register<tapeout_test::Counter> counter{};`. Keep out-of-line method definitions
in a separate `.cpp` so a board can link those methods without pulling in the registry and running
the registration constructors. Link the whole node library into the dump program.
See [custom values](cpp/tests/nodes/structs.hpp) and [Registry and Python bindings](src/tapeout/codegen/README.md).

### Cleanup

Use `cleanup` to reset state shared by handlers during one update. For example,
[TickVolume](cpp/tests/nodes/cleanup.hpp) adds buys and sells to the same total and resets
it with `void cleanup() noexcept { total = 0.0; }`. List the method with
`TAPEOUT_METHOD(cleanup, TickVolume, cleanup)`. A node can have one such method. It must
be a non-static `noexcept` member that returns `void` and takes no arguments.

The board calls it once if any `compute` or `event` method on that node ran, even if a
method threw. This happens when the board clears event flags, before the next input write
or group call, or when you call `board.cleanup()`. For a mapped node, cleanup runs on
every element. The board also calls cleanup at the end of construction for nodes whose
`compute` ran during initial propagation. It doesn't call cleanup at destruction.

Cleanup can't change outputs. To signal that a value belongs to this update, use `EventOut`.

### Tensor ports

Use `Vector<T, N>` or `Matrix<T, Rows, Cols>` inside `In`, `Out`, `EventIn` or `EventOut`.
The port borrows the board's storage for the duration of the call. Write `double`, not
`const double`, even on an input. Tapeout makes inputs read-only.

Use `EphemeralOut` instead of `Out` when one method writes the whole tensor on every call.
The same members are available, but storage may be uninitialized. Write each element
before reading it and fill the entire tensor or call `invalidate()` before returning.
Tapeout can reuse the storage after the last reader in the update.

Here are two nodes for `nodes/tensors.hpp`. `RollingTensor` keeps a running sum of the last
`window` vectors. Each event subtracts the oldest sample and adds the new one. It expects
finite samples. Update history in an event handler: `compute` can run any number of times,
even when no new sample has arrived.

`N` is a template parameter because it's part of the port type and the compiler can use it
to optimize the loop. `window` is a runtime parameter because it only sizes the node's history.
One compiled `RollingTensor<N>` works for every window, so you can change the length when
you create the board.

```cpp
#pragma once
#include <tapeout/node.hpp>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

template <std::size_t N>
struct RollingTensor {
    std::vector<std::array<double, N>> history;
    std::array<double, N> total{};
    std::size_t next = 0;

    static RollingTensor init(tapeout::Param<std::size_t, "window"> window) {
        if (*window == 0) throw std::invalid_argument("RollingTensor window must be positive");
        RollingTensor node;
        node.history.resize(*window);
        return node;
    }

    void on_x(tapeout::EventIn<tapeout::Vector<double, N>, "x"> x,
              tapeout::Out<tapeout::Vector<double, N>, "out"> out) {
        for (std::size_t i = 0; i < N; ++i) {
            total[i] -= history[next][i];
            total[i] += x[i];
            history[next][i] = x[i];
            out[i] = total[i];
        }
        if (++next == history.size()) next = 0;
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, RollingTensor, init),
                                             TAPEOUT_METHOD(event, RollingTensor, on_x)>;
};

TAPEOUT_TEMPLATE(RollingTensor, "nodes/tensors.hpp", tapeout::Nttp<std::size_t, "n">);
```

`Sum` needs no storage of its own. Leave out the length and one compiled function works
for every input length. The graph still fixes the size before the board runs.

```cpp
struct Sum {
    static void compute(tapeout::In<tapeout::Vector<double>, "x"> x,
                        tapeout::Out<double, "out"> out) {
        double total = 0;
        for (double value : x.span()) total += value;
        out.set(total);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Sum, compute)>;
};

TAPEOUT_TYPE(Sum, "nodes/tensors.hpp");
```

Register the template once, alongside the ordinary node, in `nodes/tensors.cpp`:

```cpp
#include "nodes/tensors.hpp"
#include <tapeout/registry.hpp>

static const tapeout::RegisterFamily<RollingTensor> rolling{};
static const tapeout::Register<Sum> sum{};
```

Add `nodes/tensors.cpp` to `SOURCES` in the [node library](#building-a-node-library-in-another-project)
and rebuild `my_nodes_generate`. Python needs both Tapeout and the generated `my_nodes.py`.
From the project root in the example above, run
`export PYTHONPATH="$PWD/tapeout/src:$PWD/build/generated${PYTHONPATH:+:$PYTHONPATH}"`.

Python infers `n` from the input, so you supply only `window`. Each update of `x` adds
one sample to the window.

```python
from tapeout import Graph
from my_nodes import F64, RollingTensor, Sum

with Graph() as g:
    x = F64.external_tensor("x", (32,))
    y = RollingTensor(x=x, window=100)
    g.add_output("total", Sum(x=y))
```

An output sized by a number or a template parameter needs nothing more. If the size is
dynamic or computed, like `Vector<double, 2 * N>`, name a
[Python function that returns it](src/tapeout/codegen/README.md#tensor-output-shapes).

To sample on another event, pass `x.trigger_like(tick)` instead of `x`. To emit an event,
write the `EventOut` elements and call `trigger()` when they're ready. Writing alone
doesn't fire the event.

Tensor ports require contiguous, column-major storage. A 2×3 matrix stores the two
elements of column 0 first, then column 1, then column 2. Use `m(r, c)` to index it.
`Matrix<double, 2>` fixes the row count and leaves `m.cols()` dynamic. `Matrix<double>`
leaves both `m.rows()` and `m.cols()` dynamic. Inside a node, `m.col(c)` is contiguous
and `m.row(r)` steps by `m.rows()` elements. In Python, a column such as `m[:, 1]` can feed
a tensor port. A row of a matrix with several rows, a transpose or a stepped slice can't,
because its elements aren't next to each other. Use a node to write them into a new output.

If a node header includes `<tapeout/eigen.hpp>`, make Eigen's include directory `PUBLIC`
on the node library, for example `target_include_directories(my_nodes SYSTEM PUBLIC "${EIGEN_DIR}")`
where `EIGEN_DIR` contains `Eigen/Core`. The generated board includes the node header too,
so a `PRIVATE` include directory won't reach the board compiler.
For example, the body of `Sum::compute` can be `out.set(tapeout::as_eigen(x).sum());`.
The map shares the original storage and keeps fixed sizes in its type. Like `data()`,
it requires an always-loadable input element type. See the [matrix product and row
examples](cpp/tests/eigen_test.cpp). Other Tapeout headers don't need Eigen.

### Reorderable float math

By default the compiler keeps float operations in the order you wrote them. Include
[`<tapeout/algebraic.hpp>`](cpp/include/tapeout/algebraic.hpp) where speed matters more than
the last digits. Results computed elsewhere on the board don't change.

```cpp
out.set(tapeout::algebraic_dot(weights, prices));   // also algebraic_sum

tapeout::Algebraic mid = *bid;                      // every step may be reordered
mid = (mid + *ask) / 2;

static void compute(In<double, "x"> x, In<double, "y"> y, Out<double, "out"> out) {
    TAPEOUT_ALGEBRAIC                               // everything written in this block
    out.set(*x * *x + *y);
}
```

NaN and infinity checks still work, but check inputs, not just results: `(a - b) + b` may become
`a`, which hides a NaN in `b`. GCC only speeds up `algebraic_sum` and `algebraic_dot`.

### Lists of inputs

Use `ListIn` to read several edges in order. For `ListSum(values=[bid, ask, bid])`,
the node sees three prices, each with its own validity:

```cpp
static void compute(tapeout::ListIn<double, "values"> values, tapeout::Out<double, "out"> out) {
    double total = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values.is_valid(i)) total += values[i];
    }
    out.set(total);
}
```

`ConcatTensors(tensors=[x, m[:, 1]])` joins a vector and a matrix column. They can have
different lengths. Each member must be contiguous, just like a single tensor input.

```cpp
static void compute(tapeout::ListIn<tapeout::Vector<double>, "tensors"> tensors,
                    tapeout::Out<tapeout::Vector<double>, "out"> out) {
    std::size_t next = 0;
    for (auto tensor : tensors) {
        for (double value : tensor.span()) out[next++] = value;
    }
}
using tapeout_shapes = tapeout::shapes<tapeout::Shape<"out", "my_shapes.concat">>;
```

The [shape function](src/tapeout/codegen/README.md#tensor-output-shapes) adds up the lengths.
For equal lengths, use `ListIn<Vector<double, K>, "tensors", N>`: Python infers `K` from
each vector and `N` from the list. See [StackTensors](cpp/tests/nodes/lists.hpp).

### Templated node families and compile-time outputs

Use `TAPEOUT_TEMPLATE` for a node or custom value with C++20 non-type template parameters.
Put rules about those parameters in the template. For example, if `FFT<N>` requires a
power-of-two input length, use `static_assert(std::has_single_bit(N))` with `<bit>` and
an unsigned `N`.

If the default registration probes don't compile, give two distinct, finite examples.
For that `FFT<N>`, use `tapeout::Nttp<std::size_t, "n", 8, 16>`.
For a struct use `tapeout::Nttp<Cfg, "cfg", Cfg{1, 10}, Cfg{1, 20}>`.
The compiler rejects non-finite scalar examples. The registry dumper checks struct fields.
Registration uses the examples to infer port types. They don't restrict graph arguments:
`FFT<32>` still works.

For compile-time constants that should live in shared `inline constexpr` storage rather than
per-board memory, use a stateless `init`-only node with `tapeout::ConstOut<T, Name>` (such as
`tapeout::ConstantF32` / `tapeout::ConstantF64` in `<tapeout/constant.hpp>`). Migrating from the
old built-in `Graph.add_constant`: register `static const tapeout::RegisterFamily<tapeout::ConstantF64> reg_c64{};`
(and `ConstantF32` if needed) in your node library and call the generated `ConstantF64(value=1.5)`
node (or bind operator literals via `ConstantF64` in your magic-method module).
If a `ListIn` reads such a constant, the board also holds a copy for the list.

Node and value destructors must not throw, including when a later initializer fails.

Use scalar `EphemeralOut` only when one method owns the output and writes it exactly once on every normal
return. Call `set`, `invalidate` or `emplace`. Only `emplace` returns a reference to the initialized
value. Never retain it after the call. Debug builds assert if you write twice. Use `Out` if
several methods write the same port.

## Testing a generated board

Python tests drive a graph with `run_board` from [`tests/emit/server.py`](tests/emit/server.py). It builds the board, starts it with the graph's parameters and keeps it running for the whole block:

```python
with run_board(tmp_path, g, registry) as board:
    board.set(x=[2, 5], offset=3)
    board.call()
    assert board.get("shifted") == [5, 8]
    board.set(tick=None)
    board.call(cleanup=False)
    assert board.event("alert") == (8, True)
```

A command the board rejects raises `BoardError` and leaves the board running. If the board exits early, the test fails with its exit code and stderr. To start one build several times, call `build_server` once and `server.start(params)` for each board. The [server tests](tests/emit/test_server.py) show both.

To drive a board without Python, build `cmake --build build --target tapeout_server`. Run `build/tapeout_server /path/to/board.so [params.json]` with a trusted [shared board](src/tapeout/emit/README.md#compile-and-link). The optional file holds the raw parameter array. The server loads one board, replies to each line of JSON on stdout and exits on EOF. Send node diagnostics to stderr.

```jsonl
{"cmd":"set_external","name":"px","value":101.5}
{"cmd":"call_group_main_only","name":"prices"}
{"cmd":"get_event","name":"alert"}
{"cmd":"call_cleanup"}
```

`get_event` returns e.g. `{"status":"ok","data":101.5,"fired":true}`. Use `get_output` for plain values, which have no `fired` field. Both commands reject the wrong kind. `call_main_only` runs the `all` group. `call` and `call_group` also clean up, so use the `_main_only` forms to inspect events before cleanup. A failed command replies with `{"status":"error","message":"..."}` and leaves the process running.

The built-in server supports `F32`, `F64` and `Unit`. Send `null` for a pulse or an invalid value, `"inf"` and `"-inf"` for infinities, and flat arrays for buffers. For other types, link a test executable to `tapeout_testing`, include `<tapeout/testing/server.hpp>` and the board's value headers, and list the extra port types once:

```cpp
int main(int argc, char** argv) {
    return tapeout::testing::server<my_nodes::BBO>(argc, argv);
}
```

Commands reject extra fields before changing the board. The stdio protocol uses Breadboard's float spelling. The parameter file goes directly to the board and uses `"NaN"`, `"Infinity"` and `"-Infinity"`.

List each concrete type you use, for example `server<Vec<3>, Vec<5>>`. The server reads all members of an aggregate recursively, even for nonassignable outputs. No field list or JSON functions are needed. Use the same executable for every graph with those types.

Send `std::array` members as JSON arrays of the declared length. For example, `Vec<3>` with one member `data` takes `{"data":[1,2,3]}`. `set_external` rejects a wrong length or a nonassignable input without changing the value. The [C++ application API](cpp/README.md) has no JSON dependency.

Use `std::string` for writable text. A `std::string_view` can be read from a board, but cannot borrow a request's temporary JSON. Integer fields require in-range JSON integers. Invalid values appear as `null` even inside other values.

As with runtime parameters, a JSON integer must be exactly representable in the destination float type. `F32` accepts `16777218` but rejects `16777217`. If any field or buffer element fails to decode, `set_external` leaves the previous value and trigger unchanged.

## Pull requests are small and stacked

One pull request does one thing and builds and passes its tests on its own. Work that needs several steps is a
stack: a chain of branches where each pull request is based on the branch below it and the bottom one is based on
`master`.

Branch names: `<stack>/<NN>-<topic>`, for example `nodedef/03-reflection`. `NN` is the position in the stack.

One-time setup in your clone, so that one rebase moves every branch of a stack:

```
git config rebase.updateRefs true
```

Opening a stack:

```
git push -u origin nodedef/02-value-types nodedef/03-reflection
gh pr create --base master                 --head nodedef/02-value-types
gh pr create --base nodedef/02-value-types --head nodedef/03-reflection
```

Every pull request description starts with the stack, bottom first, with the current one marked.

Changing a pull request in the middle of a stack: commit the change on its branch, then from the top branch of the
stack run `git rebase <changed-branch>`. With `rebase.updateRefs` every branch above moves with it. Push all moved
branches with `git push --force-with-lease origin <branches>`.

Merging: bottom first. When the bottom pull request merges and its branch is deleted, GitHub retargets the next one
to `master`. Rebase the rest of the stack onto `master` and push before merging the next.
