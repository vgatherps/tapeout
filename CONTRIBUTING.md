# Contributing

## Build and test

Needs CMake 3.24 or newer, Ninja, a C++20 Clang (Apple clang 17 and LLVM 21 are the tested ones),
nlohmann_json and doctest. With Homebrew: `brew install nlohmann-json doctest`.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

Add `-DTAPEOUT_SANITIZE=ON` to the configure line to build the tests with AddressSanitizer and
UndefinedBehaviorSanitizer.
CMake fetches [reflect-cpp](https://github.com/munich-data-engineering/reflect-cpp) headers for
registration. For offline builds set `-DFETCHCONTENT_SOURCE_DIR_REFLECTCPP=/path/to/reflect-cpp`.

After configuring CMake, `pytest tests/emit` compiles generated boards with `CXX` (default `clang++`)
and `CXXFLAGS`. Add include paths to `CXXFLAGS` for `nlohmann/json.hpp` if needed; set
`TAPEOUT_REFLECTCPP_INCLUDE`, `FETCHCONTENT_SOURCE_DIR_REFLECTCPP`, or `TAPEOUT_BUILD_DIR` if
reflect-cpp headers are not under `build/_deps/reflectcpp-src/include`.
Tests use the checked-in example registry by default. To use a fresh dump, run
`build/cpp/tests/dump_test_registry > build/nodes.json`
and set `TAPEOUT_TEST_REGISTRY=build/nodes.json`.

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
Registration reads every field in declaration order. Use an aggregate without bases. Scalar parameters need
no declaration. See the [integer graph value](cpp/tests/nodes/count.hpp) for `ValueSpec` and `TAPEOUT_TYPE`.

```cpp
TAPEOUT_TYPE(tapeout_test::Counter, "nodes/basic.hpp");
TAPEOUT_TYPE(tapeout_test::ConstantInit, "nodes/basic.hpp");
```

In a [registration source file](cpp/tests/nodes/basic.cpp), include `<tapeout/registry.hpp>` and
instantiate `tapeout::Register<tapeout_test::Counter> counter{};`. Keep out-of-line method definitions
in a separate `.cpp` so a board can link those methods without pulling in the registry and running
the registration constructors. Link the whole node library into the dump program.
See [custom values](cpp/tests/nodes/structs.hpp) and [Registry and Python bindings](src/tapeout/codegen/README.md).

Node and value destructors must not throw, including when a later initializer fails.

Use `EphemeralOut` only when one method owns the output and writes it exactly once on every normal
return. Call `set`, `invalidate` or `emplace`. Only `emplace` returns a reference to the initialized
value. Never retain it after the call. Use `Out` if several methods write the same port.

Compile the board and node library with matching `NDEBUG` settings. Debug builds check for double
writes and for missed writes outside exception unwinding. Release ports are trivially destructible.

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
