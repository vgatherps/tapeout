"""Declarative specification models for generated Python magic and fluent methods.

Codegen emits only a thin typed dispatch layer (static annotations, ``@overload`` stubs,
runtime ``isinstance`` checks, and ``NotImplemented`` / ``TypeError`` fallbacks) delegating
to handwritten Python functions specified as ``"module.path:function_name"``.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from tapeout.codegen.registry import require_module_path, require_python_identifier

BUILTIN_ARG_TYPES: frozenset[str] = frozenset({"int", "float", "bool", "str"})

FORBIDDEN_DUNDERS: frozenset[str] = frozenset({"__eq__", "__ne__", "__bool__"})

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

type ArgTypeSpec = str | tuple[str, ...]


def parse_target(target: str) -> tuple[str, str]:
    """Parse and validate a ``'module.path:function_name'`` target reference."""
    if ":" not in target:
        raise ValueError(
            f"target {target!r} must be in 'module.path:function_name' format"
        )
    mod_path, func_name = target.rsplit(":", 1)
    require_module_path(mod_path, context="magic target module")
    require_python_identifier(func_name, context="magic target function")
    return mod_path, func_name


def _normalize_arg_spec(spec: ArgTypeSpec, *, context: str) -> tuple[str, ...]:
    items = (spec,) if isinstance(spec, str) else tuple(spec)
    if not items:
        raise ValueError(f"{context} must specify at least one type")
    seen: set[str] = set()
    for item in items:
        if not item:
            raise ValueError(f"{context} contains empty type name")
        if item in seen:
            raise ValueError(f"{context} contains duplicate type {item!r}")
        seen.add(item)
    return items


@dataclass(frozen=True)
class OpOverload:
    """One typed dispatch overload delegating to a handwritten Python function.

    - ``target``: ``"module.path:function_name"`` (or relative ``".ops:fn"``).
    - ``args``: per-parameter allowed types (each a type name or tuple of type names,
      mixing registered Tapeout types like ``"F64"`` / ``"trading::Spread"`` with
      Python builtins ``"float"``, ``"int"``, ``"bool"``, ``"str"``).
      For a 1-parameter method where ``args`` is empty, defaults to the owner type.
    - ``returns``: registered return value type name (defaults to the owner type).
    - ``returns_event``: if True, annotates and validates an ``[Event]`` return value.
    - ``self_event``: if True, annotates ``self`` as ``OwnerType[Event]``.
    """

    target: str
    args: tuple[ArgTypeSpec, ...] = ()
    returns: str | None = None
    returns_event: bool = False
    self_event: bool = False

    def __post_init__(self) -> None:
        parse_target(self.target)
        norm = tuple(
            _normalize_arg_spec(a, context=f"OpOverload({self.target!r}) arg[{i}]")
            for i, a in enumerate(self.args)
        )
        object.__setattr__(self, "args", norm)


@dataclass(frozen=True)
class OpMethod:
    """Specification for one magic or fluent method generated on a Tapeout value type."""

    name: str
    overloads: tuple[OpOverload, ...]
    params: tuple[str, ...] = ()
    reflected: str | None = None
    commutative: bool = False
    reflected_target: str | None = None
    doc: str | None = None

    def __post_init__(self) -> None:
        require_python_identifier(self.name, context="OpMethod.name")
        if self.name in FORBIDDEN_DUNDERS:
            raise ValueError(
                f"OpMethod({self.name!r}) is forbidden on graph values to prevent silent "
                f"Python boolean conversion; use explicit fluent methods (e.g. `.eq()`) or "
                f"bitwise `&`/`|`/`~` instead"
            )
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
        if self.reflected_target is not None:
            if self.reflected is None:
                raise ValueError(
                    f"OpMethod({self.name!r}) sets reflected_target without a reflected method"
                )
            if self.commutative:
                raise ValueError(
                    f"OpMethod({self.name!r}) cannot combine commutative=True with reflected_target"
                )
            parse_target(self.reflected_target)


@dataclass(frozen=True)
class MagicSpec:
    """Top-level declarative magic/fluent method specification for codegen."""

    types: Mapping[str, tuple[OpMethod, ...]] = field(default_factory=dict)
    tensors: Mapping[str, Mapping[str, str]] = field(default_factory=dict)

    @classmethod
    def merge(cls, *specs: MagicSpec) -> MagicSpec:
        """Merge multiple ``MagicSpec`` objects, rejecting duplicate method names on a type."""
        merged: dict[str, list[OpMethod]] = {}
        tensors: dict[str, dict[str, str]] = {}
        seen_by_type: dict[str, set[str]] = {}
        for spec in specs:
            for type_name, methods in spec.types.items():
                dest = merged.setdefault(type_name, [])
                seen = seen_by_type.setdefault(type_name, set())
                for m in methods:
                    for mname in (m.name, *( (m.reflected,) if m.reflected else () )):
                        if mname in seen:
                            raise ValueError(
                                f"MagicSpec.merge collision: {type_name}.{mname} defined twice"
                            )
                        seen.add(mname)
                    dest.append(m)
            for type_name, ops in spec.tensors.items():
                targets = tensors.setdefault(type_name, {})
                for name, target in ops.items():
                    if name in targets:
                        raise ValueError(
                            f"MagicSpec.merge collision: tensor {type_name}.{name} defined twice"
                        )
                    targets[name] = target
        return cls(types={k: tuple(v) for k, v in merged.items()}, tensors=tensors)


def unary_op(
    name: str,
    target: str,
    *,
    returns: str | None = None,
    returns_event: bool = False,
    self_event: bool = False,
    doc: str | None = None,
) -> OpMethod:
    """Concise helper for unary magic methods (``__neg__``, ``__invert__``) or 0-arg methods."""
    return OpMethod(
        name=name,
        params=(),
        overloads=(
            OpOverload(
                target=target,
                returns=returns,
                returns_event=returns_event,
                self_event=self_event,
            ),
        ),
        doc=doc,
    )


def binary_op(
    name: str,
    target: str,
    *,
    rhs: ArgTypeSpec | None = None,
    returns: str | None = None,
    returns_event: bool = False,
    self_event: bool = False,
    reflected: str | None = None,
    commutative: bool = False,
    reflected_target: str | None = None,
    doc: str | None = None,
) -> OpMethod:
    """Concise helper for single-overload binary magic or fluent methods.

    When ``rhs`` is ``None``, defaults to the owner type at resolution time.
    """
    return OpMethod(
        name=name,
        params=("rhs",),
        reflected=reflected,
        commutative=commutative,
        reflected_target=reflected_target,
        overloads=(
            OpOverload(
                target=target,
                args=(rhs,) if rhs is not None else (),
                returns=returns,
                returns_event=returns_event,
                self_event=self_event,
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
