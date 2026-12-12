"""Declarative specification models for generated Python magic and fluent methods."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from tapeout.codegen.registry import require_module_path, require_python_identifier

LiteralPyType = Literal["int", "float", "bool", "str"]

UNARY_DUNDERS: frozenset[str] = frozenset(
    {
        "__neg__",
        "__pos__",
        "__abs__",
        "__invert__",
    }
)

BINARY_DUNDERS: frozenset[str] = frozenset(
    {
        "__add__",
        "__sub__",
        "__mul__",
        "__matmul__",
        "__truediv__",
        "__floordiv__",
        "__mod__",
        "__pow__",
        "__lshift__",
        "__rshift__",
        "__and__",
        "__xor__",
        "__or__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__eq__",
        "__ne__",
    }
)

REFLECTED_DUNDERS: frozenset[str] = frozenset(
    {
        "__radd__",
        "__rsub__",
        "__rmul__",
        "__rmatmul__",
        "__rtruediv__",
        "__rfloordiv__",
        "__rmod__",
        "__rpow__",
        "__rlshift__",
        "__rrshift__",
        "__rand__",
        "__rxor__",
        "__ror__",
    }
)

ALLOWED_DUNDERS: frozenset[str] = UNARY_DUNDERS | BINARY_DUNDERS | REFLECTED_DUNDERS


@dataclass(frozen=True)
class LiteralSpec:
    """Declares how Python literal values are lifted into a generated Tapeout value type.

    Example::

        LiteralSpec(py_types=("float", "int"), node="Constant", cast="float")

    When ``node`` takes a single-field param struct (e.g. ``ConstantInit(value: f64)``),
    ``param_field`` is inferred automatically if omitted.
    """

    py_types: tuple[LiteralPyType, ...]
    node: str
    param_field: str | None = None
    cast: LiteralPyType | None = None

    def __post_init__(self) -> None:
        if not self.py_types:
            raise ValueError("LiteralSpec.py_types must be non-empty")
        valid = {"int", "float", "bool", "str"}
        seen: set[str] = set()
        for pt in self.py_types:
            if pt not in valid:
                raise ValueError(f"unsupported LiteralSpec py_type {pt!r}")
            if pt in seen:
                raise ValueError(f"duplicate LiteralSpec py_type {pt!r}")
            seen.add(pt)
        require_python_identifier(self.node, context="LiteralSpec.node")
        if self.param_field is not None:
            require_python_identifier(self.param_field, context="LiteralSpec.param_field")
        if self.cast is not None and self.cast not in valid:
            raise ValueError(f"unsupported LiteralSpec cast {self.cast!r}")


@dataclass(frozen=True)
class NodeTarget:
    """Binds a generated method overload directly to a registered C++ node factory.

    ``ports`` lists the C++ node's input port names in ``(self, *method_params)`` order.
    """

    node: str
    ports: tuple[str, ...]

    def __post_init__(self) -> None:
        require_python_identifier(self.node, context="NodeTarget.node")
        if not self.ports:
            raise ValueError(f"NodeTarget({self.node!r}) must bind at least one port for 'self'")
        seen: set[str] = set()
        for p in self.ports:
            require_python_identifier(p, context=f"NodeTarget({self.node!r}) port")
            if p in seen:
                raise ValueError(f"NodeTarget({self.node!r}) has duplicate port {p!r}")
            seen.add(p)


@dataclass(frozen=True)
class CallableTarget:
    """Escape hatch delegating a generated method overload to a Python helper function."""

    module: str
    function: str

    def __post_init__(self) -> None:
        require_module_path(self.module, context="CallableTarget.module")
        require_python_identifier(self.function, context="CallableTarget.function")


type OpTarget = NodeTarget | CallableTarget


@dataclass(frozen=True)
class OpOverload:
    """One typed dispatch overload of an ``OpMethod``.

    - ``arg_types``: registered C++ type names for each parameter after ``self``.
      For a 1-parameter method where ``arg_types`` is omitted (empty), defaults to the
      owner type at resolution time (convenient for homogeneous binary ops).
    - ``allow_literals``: per-parameter flags enabling ``LiteralSpec`` coercion.
    - ``return_type`` / ``return_is_event``: inferred automatically for ``NodeTarget``;
      required for ``CallableTarget``.
    """

    target: OpTarget
    arg_types: tuple[str, ...] = ()
    allow_literals: tuple[bool, ...] = ()
    return_type: str | None = None
    return_is_event: bool = False


@dataclass(frozen=True)
class OpMethod:
    """Specification for one magic or fluent method generated on a Tapeout value type."""

    name: str
    overloads: tuple[OpOverload, ...]
    params: tuple[str, ...] = ()
    reflected: str | None = None
    commutative: bool = False
    doc: str | None = None

    def __post_init__(self) -> None:
        require_python_identifier(self.name, context="OpMethod.name")
        if self.name.startswith("_") and self.name not in ALLOWED_DUNDERS:
            raise ValueError(
                f"OpMethod name {self.name!r} starts with '_' but is not a supported dunder"
            )
        if not self.overloads:
            raise ValueError(f"OpMethod({self.name!r}) must declare at least one overload")
        seen_params: set[str] = set()
        for p in self.params:
            require_python_identifier(p, context=f"OpMethod({self.name!r}) param")
            if p == "self":
                raise ValueError(f"OpMethod({self.name!r}) param must not be named 'self'")
            if p in seen_params:
                raise ValueError(f"OpMethod({self.name!r}) has duplicate param {p!r}")
            seen_params.add(p)
        if self.name in UNARY_DUNDERS and self.params:
            raise ValueError(f"unary dunder {self.name!r} must not declare params")
        if self.name in (BINARY_DUNDERS | REFLECTED_DUNDERS) and len(self.params) != 1:
            raise ValueError(f"binary dunder {self.name!r} must declare exactly one param")
        if self.reflected is not None:
            if self.reflected not in REFLECTED_DUNDERS:
                raise ValueError(
                    f"OpMethod({self.name!r}) reflected={self.reflected!r} is not a valid "
                    f"reflected binary dunder"
                )
            if len(self.params) != 1:
                raise ValueError(
                    f"OpMethod({self.name!r}) with reflected={self.reflected!r} must have "
                    f"exactly one param"
                )
        if self.commutative and self.reflected is None:
            raise ValueError(
                f"OpMethod({self.name!r}) sets commutative=True without a reflected method"
            )


@dataclass(frozen=True)
class MagicSpec:
    """Top-level declarative magic/fluent method specification for codegen."""

    literals: Mapping[str, LiteralSpec] = field(default_factory=dict)
    types: Mapping[str, tuple[OpMethod, ...]] = field(default_factory=dict)


def unary_op(
    name: str,
    target: OpTarget,
    *,
    return_type: str | None = None,
    return_is_event: bool = False,
    doc: str | None = None,
) -> OpMethod:
    """Concise helper for unary magic methods (``__neg__``, ``__abs__``) or 0-arg fluent ops."""
    return OpMethod(
        name=name,
        params=(),
        overloads=(
            OpOverload(
                target=target,
                return_type=return_type,
                return_is_event=return_is_event,
            ),
        ),
        doc=doc,
    )


def binary_op(
    name: str,
    target: OpTarget,
    *,
    reflected: str | None = None,
    commutative: bool = False,
    rhs_type: str | None = None,
    allow_literal: bool = False,
    return_type: str | None = None,
    return_is_event: bool = False,
    doc: str | None = None,
) -> OpMethod:
    """Concise helper for single-overload binary magic or fluent methods.

    When ``rhs_type`` is ``None``, it defaults to the owner value type at resolution time.
    """
    return OpMethod(
        name=name,
        params=("rhs",),
        reflected=reflected,
        commutative=commutative,
        overloads=(
            OpOverload(
                target=target,
                arg_types=(rhs_type,) if rhs_type is not None else (),
                allow_literals=(allow_literal,),
                return_type=return_type,
                return_is_event=return_is_event,
            ),
        ),
        doc=doc,
    )


def load_magic_spec(spec_ref: str) -> MagicSpec:
    """Load a ``MagicSpec`` from ``'path/to/file.py:ATTR'`` or ``'module.path:ATTR'``.

    If ``:ATTR`` is omitted, defaults to ``MAGIC_SPEC``.
    """
    if ":" in spec_ref:
        target, attr = spec_ref.rsplit(":", 1)
    else:
        target, attr = spec_ref, "MAGIC_SPEC"
    require_python_identifier(attr, context="--magic attribute")

    path = Path(target)
    if path.suffix == ".py" or path.exists():
        if not path.is_file():
            raise ValueError(f"magic spec file not found: {path}")
        spec = importlib.util.spec_from_file_location("_tapeout_user_magic_spec", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load Python module from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        require_module_path(target, context="--magic module")
        mod = importlib.import_module(target)

    obj = getattr(mod, attr, None)
    if not isinstance(obj, MagicSpec):
        raise TypeError(
            f"magic spec {spec_ref!r} must resolve to a MagicSpec instance, "
            f"got {type(obj).__name__}"
        )
    return obj
