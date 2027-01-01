"""Graph definitions and their input and output sequences."""

from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from tapeout import Graph, Scalar, Tensor, map_expr

type Values = dict[str, float | list[float]]


@dataclass(frozen=True)
class Step:
    inputs: Values
    outputs: Values


@dataclass(frozen=True)
class Shape:
    graph: Graph
    steps: tuple[Step, ...]
    mark: tuple[str, ...] = ()
    every: int = 1


@dataclass
class _Adds:
    nodes: ModuleType
    opaque: float
    index: int = 0

    def __call__(self, a: Scalar, b: Scalar) -> Scalar:
        i = self.index
        self.index += 1
        opaque = int(self.index * self.opaque) > int(i * self.opaque)
        add = self.nodes.AddOutOfLine if opaque else self.nodes.Add
        result: Scalar = add(a=a, b=b)
        return result

    def reduce(self, layer: list[Scalar]) -> Scalar:
        while len(layer) > 1:
            layer = [self(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]
        return layer[0]


def tree(nodes: ModuleType, n: int, opaque: float = 0.0) -> Shape:
    inputs: Values = {f"input_{i}": 1.0 for i in range(n)}
    with Graph() as g:
        leaves = [nodes.F64.external(name) for name in inputs]
        g.add_output("result", _Adds(nodes, opaque).reduce(leaves))
    return Shape(g, (Step(inputs, {"result": float(n)}),))


def _chain(add: _Adds, x: Scalar, weights: range) -> Scalar:
    """Add a different runtime value at every step, so the compiler can't merge any adds."""
    for weight in weights:
        x = add(x, add.nodes.ConstLeaf(weight=float(weight)))
    return x


def fanout(nodes: ModuleType, n: int, opaque: float = 0.0) -> Shape:
    return streams(nodes, n, 1, opaque)


def streams(nodes: ModuleType, width: int, depth: int, opaque: float = 0.0) -> Shape:
    add = _Adds(nodes, opaque)
    weights = range(1, width * depth + 1)
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (width,))
        tips = [_chain(add, x[i], weights[i * depth:(i + 1) * depth]) for i in range(width)]
        g.add_output("result", add.reduce(tips))
    expected = float(width + sum(weights))
    return Shape(g, (Step({"x": [1.0] * width}, {"result": expected}),), ("x",))


def grid(
    nodes: ModuleType, batches: int, streams: int, depth: int, opaque: float = 0.0,
) -> Shape:
    outputs: Values = {}
    counts = [1 + stream % 3 for stream in range(streams)] * batches
    chain = 0
    weight = 1
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (sum(counts),))
        for i, count in enumerate(counts):
            stream = i % streams
            # Repeat each stream's mix of adds across batches.
            add = _Adds(nodes, opaque, index=stream * 3)
            steps = depth + 2 * (stream % 4)
            weights = range(weight, weight + count * steps)
            weight = weights.stop
            result = _chain(add, x[chain], weights[:steps])
            for k in range(1, count):
                tip = _chain(add, x[chain + k], weights[k * steps:(k + 1) * steps])
                result = add(result, tip)
            chain += count
            g.add_output(f"out_{i}", result)
            outputs[f"out_{i}"] = float(count + sum(weights))
    return Shape(g, (Step({"x": [1.0] * chain}, outputs),), ("x",))


def hourglass(nodes: ModuleType, n: int, opaque: float = 0.0) -> Shape:
    add = _Adds(nodes, opaque)
    offsets, scales = range(5, 5 + n), range(5 + n, 5 + 2 * n)
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (4,))
        roots = [_chain(add, x[i], range(i + 1, i + 2)) for i in range(4)]
        # Scale each tip by its own value, or the compiler could merge tips that share a root.
        tips = [
            nodes.Multiply(
                a=_chain(add, roots[i % 4], offsets[i:i + 1]),
                b=nodes.ConstLeaf(weight=float(scale)),
            )
            for i, scale in enumerate(scales)
        ]
        g.add_output("result", add.reduce(tips))
    expected = float(sum(
        (i % 4 + 2 + offset) * scale
        for i, (offset, scale) in enumerate(zip(offsets, scales, strict=True))
    ))
    return Shape(g, (Step({"x": [1.0] * 4}, {"result": expected}),), ("x",))


def handlers(nodes: ModuleType) -> Shape:
    with Graph() as g:
        a = nodes.F64.external("a")
        z = nodes.F64.external("z")
        total = nodes.Add(a=z, b=nodes.ConstLeaf(weight=1.0))
        value = nodes.RunningSum(initial=0.0, decay=a, input=total, reset_value=z)
        g.add_output("result", nodes.Add(a=value, b=nodes.ConstLeaf(weight=2.0)))
    # Reset leaves the sum at 1. Decay alone then adds z + 1, giving 3. The output adds 2.
    steps = (Step({"a": 1.0, "z": 1.0}, {"result": 3.0}), Step({"a": 1.0}, {"result": 5.0}))
    return Shape(g, steps, ("a", "z"))


def mapped(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        tip = nodes.F64.external_tensor("a", (n,))
        b = nodes.F64.external_tensor("b", (n, 64))
        for k in range(64):
            tip = nodes.Add.map(a=tip, b=b[:, k])
        g.add_output("result", tip)
    inputs: Values = {"a": [float(i) for i in range(n)], "b": [1.0] * (n * 64)}
    return Shape(g, (Step(inputs, {"result": [i + 64.0 for i in range(n)]}),))


def signal(nodes: ModuleType, n: int, *, fuse: bool) -> Shape:
    add = nodes.Add if fuse else nodes.Add.map
    mul = nodes.Multiply if fuse else nodes.Multiply.map

    def compute(a: Any, b: Any, offset: Any) -> Any:
        d = add(a=a, b=b)
        result = mul(a=add(a=d, b=d), b=d)
        for _ in range(2):
            result = mul(a=add(a=result, b=offset), b=d)
        return add(a=result, b=offset)

    with Graph() as g:
        a = nodes.F64.external_tensor("a", (n,))
        b = nodes.F64.external_tensor("b", (n,))
        offset = nodes.F64.external("offset")
        result = map_expr(compute, a, b, offset) if fuse else compute(a, b, offset)
        g.add_output("result", result)
    a_values = [float(i % 16) for i in range(n)]
    inputs: Values = {"a": a_values, "b": [1.0] * n, "offset": 1.0}
    expected = [2 * d**4 + d**2 + d + 1 for d in (x + 1 for x in a_values)]
    return Shape(g, (Step(inputs, {"result": expected}),), ("a", "b", "offset"))


def events(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external("x")
        one = nodes.RootOne()
        totals = []
        for weight in range(1, n + 1):
            fired = nodes.Emit(x=x, w=nodes.ConstLeaf(weight=float(weight)))
            heard = nodes.Listen(fired=fired)
            totals.append(nodes.Reader(heard=heard, one=one))
        g.add_output("result", _Adds(nodes, 0.0).reduce(totals))

    # Construction runs each reader once with a zero listener.
    expected = float(n)
    heard_sum = 0.0
    steps = []
    for value in (1.0, None, 2.0, None, None, 3.0, None):
        inputs: Values = {}
        if value is not None:
            inputs["x"] = value
            heard_sum = sum(weight + value for weight in range(1, n + 1))
        expected += heard_sum + n
        steps.append(Step(inputs, {"result": expected}))
    return Shape(g, tuple(steps), ("x",), every=2)


def pulse(nodes: ModuleType, n: int) -> Shape:
    zs: Values = {f"p{k}_z": float(k) for k in range(n)}
    others: Values = {f"p{k}_zz": 1.0 for k in range(n)}
    with Graph() as g:
        for k, (name, other_name) in enumerate(zip(zs, others, strict=True)):
            z = nodes.F64.external(name)
            other = nodes.F64.external(other_name)
            pulse = nodes.PulseEmitter(z=z)
            seen = nodes.PulseReader(pulse=pulse, other=other)
            g.add_output(f"runs_{k}", nodes.RunCounter(seen=seen, z=z))

    first: Values = {"p0_z": 0.0}
    # Construction counts once. Only a mark on a counter's own z advances it.
    counts = [1.0] * n
    steps = []
    for inputs in (zs | others, {}, zs, others, first):
        counts = [count + (f"p{k}_z" in inputs) for k, count in enumerate(counts)]
        steps.append(Step(inputs, {f"runs_{k}": count for k, count in enumerate(counts)}))
    return Shape(g, tuple(steps), tuple(zs), every=2)


def cleanup(nodes: ModuleType, n: int, *, all_active: bool = False) -> Shape:
    with Graph() as g:
        g.add_output("sum_0", nodes.TickSum(x=nodes.F64.external("c0")))
        idle = nodes.F64.external_tensor("idle", (n - 1,))
        for k in range(1, n):
            g.add_output(f"sum_{k}", nodes.TickSum(x=idle[k - 1].trigger_like(idle)))

    steps = tuple(
        Step(
            {"c0": offset, "idle": [k + offset for k in range(1, n)]},
            {f"sum_{k}": k + offset for k in range(n)},
        )
        for offset in (1.0, 0.5)
    )
    if all_active:
        return Shape(g, steps, ("c0", "idle"))
    return Shape(g, steps, ("c0",), every=2)


def _copy(
    nodes: ModuleType, g: Graph, copy: Tensor[Scalar], size: int, sources: Sequence[int],
) -> Shape:
    g.add_output("result", nodes.Add.map(a=copy, b=copy))
    steps = tuple(
        Step(
            {"x": [k + offset for k in range(size)]},
            {"result": [2.0 * (k + offset) for k in sources]},
        )
        for offset in (1.0, 0.5)
    )
    return Shape(g, steps, ("x",))


def transpose(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (n, n))
        copy = Tensor.from_2d([[x[c, r] for c in range(n)] for r in range(n)])
        return _copy(nodes, g, copy, n * n, [k // n + (k % n) * n for k in range(n * n)])


def transposemap(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (n, n))
        return _copy(nodes, g, x.T, n * n, [k // n + (k % n) * n for k in range(n * n)])


def rowbroadcast(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (n, n))
        w = nodes.F64.external_tensor("w", (n,))
        g.add_output("result", nodes.Add.map(a=x, b=w[None, :]))
    inputs: Values = {"x": [float(i) for i in range(n * n)], "w": [float(j) for j in range(n)]}
    expected = [float(i + i // n) for i in range(n * n)]
    return Shape(g, (Step(inputs, {"result": expected}),), ("x", "w"))


def rowslice(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (4, n))
        copy = Tensor.from_1d([x[1, c] for c in range(n)])
        return _copy(nodes, g, copy, 4 * n, range(1, 4 * n, 4))


def shortruns(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (4, n))
        copy = Tensor.from_2d([[x[r, c] for c in range(n)] for r in range(2)])
        return _copy(nodes, g, copy, 4 * n, [k % 2 + (k // 2) * 4 for k in range(2 * n)])


def gather(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (n,))
        copy = Tensor.from_1d([x[i] for i in reversed(range(n))])
        return _copy(nodes, g, copy, n, range(n - 1, -1, -1))


def gatherrep(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        x = nodes.F64.external_tensor("x", (n,))
        copy = Tensor.from_1d([x[0]] * n)
        return _copy(nodes, g, copy, n, [0] * n)
