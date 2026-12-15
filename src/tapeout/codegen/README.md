# Python code generation

[load_registry](registry.py) reads a C++ node library’s JSON before [generate_bundle](generate.py) creates Python value types, parameter models and node factories. Pass a `Path` or JSON string so the loader can detect duplicate keys before they disappear into a dictionary.

A registry contains exactly two arrays, `types` and `nodes`. Each node, value type and parameter struct needs its own `cpp_header` relative to an include root. Scalar parameters omit it. Value types also need a boolean `copy_assignable`, even if no node uses them. Graph types can share names with Python builtins: `int` as a graph value stays distinct from an integer parameter.

Use a public `cpp_type` such as `double`, `market::Price` or `::market::Price`. Give a template specialization a public alias in the header and register that alias. Struct fields must be valid identifiers in both C++ and Python. Parameter fields follow C++ declaration order. Value fields are optional projections in any order.

Keep methods in declaration order: their positions select the registered C++ function pointers. Only static `init` can take a parameter. Each event method names its own `event_payload` input in `event_port`. Methods may share ordinary ports, but only one method may write an `ephemeral` output.

[Codegen tests](../../../tests/test_codegen.py) cover the [C++ dump](../../../cpp/tests/golden/basic_registry.json), hand-written registries and generated factories. [Magic method tests](../../../tests/test_magic_spec.py) show how to add operators.
