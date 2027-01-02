# `tapeout.registry` — Shared v2 Registry Schema

`tapeout.registry` is the single neutral owner of the Tapeout `node_registry.json` v2 wire
schema and structural validation rules.

## Why a Neutral Owner

A node author registers C++20 nodes once and dumps a single `node_registry.json` v2 payload
(governed by `cpp/include/tapeout/node_rules.hpp`). Two distinct Python consumers read that
same payload:

```
                  C++20 dump (node_registry.json v2)
                                  │
                                  ▼
               tapeout.registry.load_registry_schema()
            (strict RFC-8259 JSON + C++ structural rules)
                      │                       │
                      ▼                       ▼
         tapeout.codegen.registry    tapeout.prep.registry
         (Python symbol/keyword/     (immutable planner lookup
          codegen-subset checks)      indexes & port tables)
```

Keeping wire declarations and C++ structural invariants here guarantees that `codegen` and
`prep` never diverge on what constitutes a valid registry:

- **Wire format & strict JSON** (`_json.py`): RFC-8259 parsing rejecting duplicate keys,
  raw `NaN`/`Infinity`, overflowing numeric literals, non-object roots, and `RecursionError`.
- **Canonical data model & structural rules** (`schema.py`):
  - `schema_version == 2` and deterministic SHA-256 `fingerprint`.
  - Value types, nodes and parameter structs may omit `cpp_header`. When supplied, use
    a path relative to an include root, such as `nodes/basic.hpp`. Each `/`-separated
    segment must match `[a-zA-Z0-9_.+-]+` and cannot be `.` or `..`.
  - An `ephemeral` output requires a single writer and a copy-assignable value type.
    `copy_assignable` defaults to `true`.
  - Unique value type `name` and unique value type `cpp_type`, non-empty struct value types,
    known field types, and acyclic struct type graphs.
  - Template parameters are scalars or non-empty structs of scalars. Runtime parameter structs
    can nest. Each field describes its own type, including `fields` for a nested struct.
    A `list`, `array`, `optional` or `matrix` describes its element in `item`. An `array`
    also has a positive `length`. A matrix item must be `f32` or `f64`. Only scalars and
    structs have a `cpp_type`.
    Declarations for the same C++ struct must agree. The registry and saved graph contracts
    reject the obsolete `bounds` key. Put node-specific constraints in C++, such as
    `static_assert(N % 2 == 0)` for a node that reads pairs of elements. Python still checks
    that template arguments fit their declared types and that tensor dimensions are positive.
  - A node needs at least one `init`, `compute` or `event` method. `init` is static with
    at most one `param` port and no event ports. `params` must match that port. Stateless
    nodes (`has_state=False`) have only static methods. An `event` method needs a matching
    read event port. A node can have one `cleanup` member without ports.
  - Each port has the same declaration across methods and cannot be both read and written.
    Tensors have rank 1 or 2. Each dimension in `dims` is a positive
    integer, a template parameter name or `null` for a dynamic size. Only `aggregate_scalar`
    and `aggregate_tensor` inputs have a `length`. It follows the same rules as a dimension
    but also accepts zero. A template parameter used as a list length counts as inferred
    even if no other input uses it. The [family resolver](family.py) checks list lengths
    both when you call a factory and when you compile a saved graph. On template nodes,
    outputs with a [Python `shape_fn`](../codegen/README.md#tensor-output-shapes) report
    `null` for every axis. The C++ compiler checks the result against any fixed sizes.
    Non-template nodes report exact sizes, which Python checks when building a graph
    or reading recorded shapes.
- **Python bindings** (`tapeout.codegen.registry`): delegates loading to
  `load_registry_schema` and layers only Python identifier, keyword, reserved-member,
  template-name, and `<Node>Outputs` collision checks.
- **Planner indexes** (`tapeout.prep.registry`): builds precomputed read/write/method/field
  lookup tables directly over `RegistrySpec`.

[`map_error` and `mapped_node_spec`](mapping.py) describe which scalar nodes can run
elementwise and which ports become tensors. Mapping requires an input and an output.
Nodes with tensor or list ports, event outputs or `ConstOut` cannot be mapped.
`map_expr_error` also rules out state and methods other than `compute` in a shared loop.
The registry still describes the original scalar methods.

For template inputs and outputs without a shape function, registration tries two examples
per parameter. If a computed size happens to match for both, it looks constant. Choose
examples that give different sizes, such as `Nttp<std::size_t, "N", 2, 6>` for `N / 2 + 1`.

[Registry tests](../../../tests/test_registry.py) cover the C++ dump and hand-written registries.
[Generated graph tests](../../../tests/test_structural_codegen_and_prep.py) cover template
arguments and output shapes in live and saved graphs.
