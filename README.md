# Tapeout

Tapeout generates C++20 for signal-processing graphs. Node libraries describe their ports in C++; Python uses the registry to build typed graphs.

- [Node examples](cpp/tests/nodes/basic.hpp) and [registration](cpp/tests/nodes/basic.cpp)
- [Registry and Python bindings](src/tapeout/codegen/README.md)
- [Python graph IR](src/tapeout/ir) and [execution plans](src/tapeout/sort/types.py)
- [Generate C++ from sorted calls](src/tapeout/emit/README.md)
- [Build and test](CONTRIBUTING.md)
