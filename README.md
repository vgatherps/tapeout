# Tapeout

Tapeout generates C++20 for signal-processing graphs. Node libraries describe their ports in C++; Python uses the registry to build typed graphs.

- [Node examples](cpp/tests/nodes/basic.hpp) and [registration](cpp/tests/nodes/basic.cpp)
- [Build a node library and generate Python bindings](CONTRIBUTING.md#building-a-node-library-in-another-project)
- [Registry and Python bindings](src/tapeout/codegen/README.md)
- [Python graph IR](src/tapeout/ir) and [execution plans](src/tapeout/sort/types.py)
- [End-to-end compilation](src/tapeout/compile/README.md) and [C++20 board emission](src/tapeout/emit/README.md)
- [Export runtime parameters](src/tapeout/prep/README.md#runtime-parameter-identity)
- [Run a shared or statically linked board from C++](cpp/README.md)
- [Build and test](CONTRIBUTING.md)
- [Run graph benchmarks](bench/README.md)
