"""Graph definitions and their input and output sequences."""

from dataclasses import dataclass
from types import ModuleType

from tapeout import Graph, Scalar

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
