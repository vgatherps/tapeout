"""Graph definitions and their input and output sequences."""

from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType

from tapeout import Graph, Scalar, Tensor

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


def _chain(add: _Adds, x: Scalar, weight: int, depth: int) -> Scalar:
    tip = add(add.nodes.ConstLeaf(weight=float(weight)), x)
    for _ in range(1, depth):
        tip = add(tip, tip)
    return tip


def fanout(nodes: ModuleType, n: int, opaque: float = 0.0) -> Shape:
    return streams(nodes, n, 1, opaque)


def streams(nodes: ModuleType, width: int, depth: int, opaque: float = 0.0) -> Shape:
    add = _Adds(nodes, opaque)
    with Graph() as g:
        x = nodes.F64.external("input_0")
        tips = [_chain(add, x, w, depth) for w in range(1, width + 1)]
        g.add_output("result", add.reduce(tips))
    expected = sum(w + 1 for w in range(1, width + 1)) * 2.0 ** (depth - 1)
    return Shape(g, (Step({"input_0": 1.0}, {"result": expected}),), ("input_0",))


def _braid(
    add: _Adds, x: Scalar, first_weight: int, stream: int, depth: int
) -> tuple[Scalar, float]:
    count = 1 + stream % 3
    weights = range(first_weight, first_weight + count)
    tips = [_chain(add, x, w, 1) for w in weights]
    for level in range(1, depth):
        shift = int(level % (count + 1) == 0)
        tips = [add(tip, tips[(i + shift) % count]) for i, tip in enumerate(tips)]
    result = tips[0]
    for tip in tips[1:]:
        result = add(result, tip)
    # Braiding permutes the right operands, so each layer doubles the sum.
    return result, sum(w + 1 for w in weights) * 2.0 ** (depth - 1)


def grid(
    nodes: ModuleType, batches: int, streams: int, depth: int, opaque: float = 0.0,
) -> Shape:
    outputs: Values = {}
    with Graph() as g:
        x = nodes.F64.external("input_0")
        for i in range(batches * streams):
            stream = i % streams
            # Repeat each stream's mix of adds across batches.
            add = _Adds(nodes, opaque, index=stream * 3)
            first = i * 3 + 1
            name = f"out_{i}"
            result, outputs[name] = _braid(add, x, first, stream, depth + 2 * (stream % 4))
            g.add_output(name, result)
    return Shape(g, (Step({"input_0": 1.0}, outputs),), ("input_0",))


def hourglass(nodes: ModuleType, n: int, opaque: float = 0.0) -> Shape:
    add = _Adds(nodes, opaque)
    with Graph() as g:
        x = nodes.F64.external("input_0")
        roots = [_chain(add, x, w, 1) for w in range(1, 5)]
        tips = [add(roots[i % 4], nodes.ConstLeaf(weight=5.0 + i)) for i in range(n)]
        g.add_output("result", add.reduce(tips))
    expected = sum(i % 4 + 2 + 5.0 + i for i in range(n))
    return Shape(g, (Step({"input_0": 1.0}, {"result": expected}),), ("input_0",))


def handlers(nodes: ModuleType) -> Shape:
    with Graph() as g:
        a = nodes.F64.external("a")
        z = nodes.F64.external("z")
        twice = nodes.Add(a=z, b=z)
        value = nodes.RunningSum(initial=0.0, decay=a, input=twice, reset_value=z)
        g.add_output("result", nodes.Add(a=value, b=value))
    # Reset leaves the sum at 1. Decay alone then adds twice z, giving 3.
    steps = (Step({"a": 1.0, "z": 1.0}, {"result": 2.0}), Step({"a": 1.0}, {"result": 6.0}))
    return Shape(g, steps, ("a", "z"))


def mapped(nodes: ModuleType, n: int) -> Shape:
    with Graph() as g:
        tip = nodes.F64.external_tensor("a", (n,))
        b = nodes.F64.external_tensor("b", (n,))
        for _ in range(64):
            tip = nodes.Add.map(a=tip, b=b)
        g.add_output("result", tip)
    inputs: Values = {"a": [float(i) for i in range(n)], "b": [1.0] * n}
    return Shape(g, (Step(inputs, {"result": [i + 64.0 for i in range(n)]}),))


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
