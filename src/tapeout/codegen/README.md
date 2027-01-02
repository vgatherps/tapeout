# Python code generation

[load_registry](registry.py) reads a C++ node library’s JSON before [generate_bundle](generate.py) creates Python value types, parameter models and node factories. Pass a `Path` or JSON string so the loader can detect duplicate keys before they disappear into a dictionary.

[The shared registry loader](../registry/README.md) reads `schema_version: 2` and the `types` and `nodes` arrays. Python-only registries can omit `cpp_header`. Value types default to `copy_assignable: true`.

`load_registry` checks that Python names are valid and don't collide with generated members. Graph types can share names with Python builtins: `int` as a graph value stays distinct from an integer parameter. Parameter fields follow C++ declaration order. Value fields are optional projections in any order.

A graph records only the declarations it uses, including nested field types. If `MakePair()` conflicts with a `Pair` already in the graph, the call records nothing. Preparation checks the same declarations on live and saved graphs. If a mismatch points to `nttp_params[0].name`, for example, regenerate the bindings against the compiler’s registry and rebuild the graph. See the [contract tests](../../../tests/test_structural_contracts.py).

`generate_nodes_code(..., types_module="shared")` can import value classes from a generated package or its `types` module. On import, the factories check that each name exports the expected family, then compare its declaration and nested fields. Regenerate both modules if those declarations change.

Keep methods in declaration order: their positions select the registered C++ function pointers. Only static `init` can take a parameter. An event method can omit `event_port` because its sole `event_payload` or `event_tensor_payload` input identifies the trigger. Methods may share ordinary ports, but only one method may write an `ephemeral` output.

Pass a generated model for a struct parameter. In type-checked code, use models for nested fields too, as in `ClampConfig(band=Band(lo=0, hi=1), scale=2)`. At runtime, nested fields also accept dictionaries.

For `std::vector` or `std::array` parameters, pass a list or tuple. NumPy arrays also work at runtime, but type checkers expect a sequence. The model stores a tuple. For example, `Segment(range=[0, 5])` has `range == (0, 5)` and `cap is None` because `cap` is optional. A fixed array needs exactly the declared number of elements. See the [parameter tests](../../../tests/emit/test_params_board.py).

For a `ParamMatrix`, pass rows of equal length, such as `weights=[[1, 2, 3], [4, 5, 6]]`. NumPy arrays work at runtime for the matrix or individual rows. In type-checked code, use lists or call `.tolist()` on the array.

Generated factories take `Tensor1D[T]` for vectors and `Tensor2D[T]` for matrices. A tensor `EventOut` returns `Tensor1D[T, Event]` or `Tensor2D[T, Event]`. Pass it directly to an event input to run the handler when the output fires. You can also pass an external or use `RollingTensor(x=data.trigger_like(tick), window=100)` to sample `data` when `tick` fires. The factory infers the template argument `n` from `data` and passes `window` to `init` at board creation. See the [tensor registry tests](../../../tests/emit/test_tensor_registry.py).

For `ListIn<double, "values">`, pass a sequence of scalar edges such as `ListSum(values=[bid, ask, bid])`. To use every element of a vector `x`, pass `list(x)`. A template length in `ListIn<double, "values", N>` is inferred from the count, including zero. With no other edges, `ListSum(values=[])` needs `with Graph()` or `graph=g`. See the [list tests](../../../tests/emit/test_list_board.py).

For `ListIn<Vector<double>, "tensors">`, pass a sequence of vectors, for example `ConcatTensors(tensors=[a, m[:, 1]])`. A `Matrix` list takes matrices instead. Open dimensions can differ between members. An empty list is valid, but cannot supply a missing template dimension or produce a zero-sized tensor. See the [tensor list tests](../../../tests/emit/test_tensor_lists.py).

In a handwritten operator, use a registered `ConstOut` template node such as `ConstantF64(value, graph=graph)` or `ConstantF32(value, graph=graph)` from [`constant.hpp`](../../../cpp/include/tapeout/constant.hpp) (or any custom node declared with `TAPEOUT_TEMPLATE` and `tapeout::Nttp<T, Name>`) for fixed compile-time literals. The graph shares equal literals at the target precision and keeps `-0.0` separate from `0.0`. They have no runtime assignment.

For a configurable constant, register `RuntimeConstantF64` or `RuntimeConstantF32` from [`constant.hpp`](../../../cpp/include/tapeout/constant.hpp). These are ordinary parameterized nodes. Two calls with the same default can [load different values](../prep/README.md#runtime-parameter-identity) on the same compiled board. Reuse the returned edge to share an assignment.

A generated factory declares every output’s concrete type before you access it. Each tensor output has its own shape, which can differ from the input shape. Rewrapping an output recovers its type, including template arguments. An unknown port or a wrong type such as `F32(y.ref, graph)` for an `F64` result raises `TypeError`. Inside `with Graph()`, using a different graph raises `ValueError` first. [Structural codegen tests](../../../tests/test_structural_codegen_and_prep.py) cover rewrapping and graph preparation.

An ordinary port reads the payload of an event. `Add(a=x.trigger_like(clock), b=y)` shares a node with `Add(a=x, b=y)`. An event port such as `EventLogger(x.trigger_like(clock))` samples `x` when `clock` fires. Relinking replaces the trigger. Only the original external can join a trigger group. Its `split()` keeps the trigger and gets independent tags. Tensor views such as `m.T.T` return plain data, even when they refer to external storage. See the [handle tests](../../../tests/test_type_hierarchy.py).

`Tensor.from_1d([price.trigger_like(a)]).trigger_like(b)[0]` gives you the plain price. Indexing still reads the original scalar after a tensor consumer gathers it. Splitting or relinking a [tensor](../types/tensor.py) shares the gather and keeps each handle's tags separate. Transposing a symbolic matrix just swaps its axes. `m.T.T` and reshaping back to the original shape reuse the original data. Consecutive reshapes preserve element order, so `m.reshape(6).reshape(3, 2)` shares its result with `m.reshape(3, 2)`. You can still export the flat view separately. The first use of `m` or a reshape of it gathers the elements once, and the others read that gather. A slice of neighbouring elements, such as the column `m[:, 1]`, gathers all of `m` and reads its part in place, so every element of `m` stays in the graph. A row, a stepped slice or `m.T` is gathered separately. See the [tensor tests](../../../tests/test_tensor_and_bag.py).

If one row contains only externals and another contains events, mypy can infer `list[object]` for the nested lists. Both rows work at runtime. Tuple rows let mypy infer the scalar family: `Tensor.from_2d([(x,), (x.trigger_like(clock),)])`.

For a commutative operator, convert literals first, then call `a, b = tapeout.order(lhs, rhs)` in the handwritten function before `Add(a=a, b=b)`. It compares payloads only, so `a + b` and `b + a` can share a node regardless of triggers. `commutative=True` controls reflected dispatch only.

[Codegen tests](../../../tests/test_codegen.py) cover the [C++ dump](../../../cpp/tests/golden/basic_registry.json), hand-written registries and generated factories. [Magic method tests](../../../tests/test_magic_spec.py) show how to add operators.

## Mapping a scalar node

Call `.map()` with at least one vector or matrix to run a scalar node once per element:

```python
with Graph() as g:
    prices = F64.external_tensor("prices", (32,))
    offset = F64.external("offset")
    adjusted = Add.map(a=prices, b=offset)
    pair = Interleaved.map(adjusted)
    g.add_output("doubled", pair.doubled)
```

Tensor inputs must have the same rank. Each axis needs the same size or size 1. A size-1 axis repeats without copying data. For example, shapes `(3, 1)` and `(1, 4)` give a `(3, 4)` output. A node with several outputs returns a handle you can import for annotations, here `InterleavedMappedOutputs`. Scalar inputs and template arguments are shared. In the example, every price gets the same offset.

Runtime parameters are shared by default, even when the parameter itself is a list. To give three counters different starting values, use `Counter.map(trigger=tick, new_value=resets, initial=tapeout.per_element([5, 10, 20]))`. The values must match the result shape after broadcasting. For a matrix, pass rows or a 2D NumPy array.

Each element has its own state. A tensor event fires once for the whole tensor and runs the handler for each element in order. A scalar event runs every handler instance with the same payload. The graph still contains just one node per `.map()` call. See the [board test](../../../tests/compile/test_compile_board.py).

Because it is one node, an update to any input runs the method for every element. If only `x` changes in `gather([x, y])`, the element for `y` runs again too. A node that keeps history should update it in an event handler, not in `compute`.

Only nodes with at least one input and one output can have `.map()`. Tensor or list ports, event outputs and `ConstOut` rule it out.

## Operators on tensors

A tensor has the operators of its element type. For example, if `F64` supports addition and negation:

```python
with Graph() as g:
    prices = F64.external_tensor("prices", (32,))
    offset = F64.external("offset")
    g.add_output("adjusted", -(prices + offset) + 1.0)
```

Operators broadcast like `.map()`. For a matrix `m` and vector `v`, `m - v` raises `ValueError` because the ranks differ. Use `m - v[:, None]` to subtract the vector from every column or `m - v[None, :]` to subtract it from every row.

A scalar or literal is shared by all elements. Tapeout runs the handwritten operator function once on a stand-in for one element. Each node it builds from that element gets its own loop. The function can use nodes that have only plain scalar inputs, and can read fields of a shared struct. Anything else, including an operator that returns an event, raises `TypeError` without adding the operator's nodes.

A named `MagicSpec` method such as `prices.clamp(0.0, limit)` runs per element when `prices` is a tensor. `limit` can be a scalar or a tensor. For a scalar receiver, use the node's `.map()` instead. Type checkers see `Tensor[Any, shape]` because the method names and return types depend on the library. Existing tensor attributes take precedence.

Use `tapeout.map_expr` to run several scalar operations in one loop:

```python
def signal(a, b, off):
    d = a - b
    return d, 2.0 * d * d + off

spread, sig = tapeout.map_expr(signal, asks, bids, offset)
```

Tapeout calls `signal` once with scalar stand-ins, so tensor operator handlers don't run. Pass every graph value `signal` uses as an argument. It can't capture a scalar or tensor from the surrounding graph.

Tapeout shares identical `map_expr` calls on the same inputs. It keeps full-shape operations in the group even if you wrote the same operation outside, so that work runs twice. An `always_live` node runs even if you ignore its result.

Nodes with runtime parameters can't run in the loop. Pass a `RuntimeConstant` such as `RuntimeConstantF64(value=2.0)` as an argument, or call the parameterized node's `.map()` outside `map_expr`.

Tensor arguments broadcast like `.map()`. Scalars and numbers are shared. Return a plain scalar or a tuple of them, each computed at the full broadcast shape. Operations at that shape must be stateless and have only a `compute` method. Smaller operations, such as doubling a `(3, 1)` input before adding a `(3, 4)` matrix, run separately.

The loop runs whenever any of its operations would run separately. In the example, changing only `offset` also recomputes `spread`. A node that reads only `spread` keeps the same events and trigger groups as with separate `.map()` calls.

Use `map_expr` for chains of operations over a few inputs. A single loop that reads dozens of tensors can be much slower than separate loops.

With a scalar on the left, Python and type checkers look at the tensor's reflected operator. Give an operator `reflected=` in the `MagicSpec` so that mypy accepts `price - prices`. A comparison has no separate reflection. `s < t` runs the element's `>` function, or its `<` if it has no `>`. mypy accepts `s < t` only if the element has `__gt__`. For an overloaded operator, type checkers use only the first signature. See the [operator tests](../../../tests/test_elementwise.py) and [type checks](../../../tests/test_magic_spec.py).

To replace a mapped loop, define both the scalar operator and its tensor handler:

```python
MAGIC_SPEC = MagicSpec(
    types={"F64": (binary_op("__add__", "my_ops:add", rhs=("F64", "float")),)},
    tensors={"F64": {"__add__": "my_ops:add_vectors"}},
)
```

The scalar operator must work on plain values in a mapped loop and return a plain value. A binary operator must accept its own type on the right. The example also accepts `float` so `prices + 1.0` works. An override applies only to the operator as written. Define and override `__lt__` and `__gt__` separately to cover both `<` and `>`.

The handler takes one plain tensor or two plain tensors of the same element type and shape, without event triggers. Tapeout calls it with their graph active. Return a plain tensor of the same shape with the scalar operator's result type, or `NotImplemented` to keep the mapped loop. With mypy, annotate a handler that can decline as `def add_vectors(a: Tensor[F64], b: Tensor[F64]) -> object`. A supported scalar or literal operand, or a non-contiguous tensor, always uses the mapped loop. Mapped nodes read dense slices and transposes in place when each axis has a fixed non-negative storage step.

Tapeout checks the scalar operator first and remembers its result type within each graph. It materializes lazy operands in caller order before dispatch so the scalar operator sees the same payload order and sharing. For a commutative operator, call `a, b = tapeout.order(a, b)` in the handler so `a + b` and `b + a` share a node.

To support `@`, register one function that multiplies two matrices of the same element type:

```python
MAGIC_SPEC = MagicSpec(tensors={"F64": {"__matmul__": "my_ops:matmul"}})

# my_ops.py
def matmul(a: Tensor2D[F64], b: Tensor2D[F64]) -> Tensor2D[F64]:
    return MatMul(a=a, b=b)
```

Tapeout passes two matrices without event triggers and calls the handler with their graph active. Return a plain matrix, even when one or both operands are vectors.

As in NumPy, `@` treats a vector on the left as a row and one on the right as a column. It removes those extra dimensions from the result, so `x @ x` for a vector `x` gives a scalar. Type checkers need to know each operand's rank (`Tensor1D` or `Tensor2D`). Whole-tensor nodes need contiguous inputs, so `m.T @ x` fails when lowering the graph if the transpose reorders elements. Use `Tensor.hstack([m.T]) @ x` to pack the transpose first. See the [board test](../../../tests/emit/test_tensor_board.py).

## Tensor output shapes

The generated module imports the functions named in [the node's `tapeout_shapes`](../../../cpp/README.md). For `Repeat` with input `x` of length `N`, `my_shapes.py` can define:

```python
def repeated(inputs: dict[str, tuple[int, ...]], params: dict[str, int]) -> tuple[int]:
    return (2 * params["N"],)
```

`inputs` contains a shape tuple for each tensor input, including events, and a tuple of member shapes for each list. It omits single scalar inputs. Three scalars give `((), (), ())`, two vectors might give `((2,), (3,))`, and an empty list gives `()`. Use `len(inputs["values"])` to count members. To [join vectors](../../../CONTRIBUTING.md#lists-of-inputs), add their lengths:

```python
def concat(inputs, params):
    return (sum(n for (n,) in inputs["tensors"]),)
```

`params` contains all explicit and inferred template arguments as Python numbers, booleans or dictionaries of fields. Runtime parameters aren't included.

Put `my_shapes.py` on `PYTHONPATH`. Don't name the module after the generated file: `my_nodes.shapes` can't be imported when `my_nodes.py` is a single file.

Return a tuple of positive integers, one per output dimension. For a non-template node, Python checks the result against any fixed sizes in the registry. For a template node, the board won't compile if the result disagrees with a fixed C++ size. Saved graphs include the result, so you can compile them without installing the shape module. See the [output shape tests](../../../tests/emit/test_output_shapes.py).
