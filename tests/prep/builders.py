"""Shared builder helpers for tapeout.prep test suites."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from tapeout.codegen import generate_bundle
from tapeout.prep.registry import (
    MethodKind,
    MethodSpec,
    NodeRegistry,
    NodeSpec,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
    PortAccess,
    PortKind,
    PortSpec,
    RegistrySpec,
    TypeFieldSpec,
    TypeKind,
    TypeSpec,
    index_registry,
)

BASIC_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "cpp"
    / "tests"
    / "golden"
    / "basic_registry.json"
)


def import_generated_basic_module(tmp_path: Path, module_name: str = "_tapeout_prep_basic") -> Any:
    """Generate and import real Python bindings from ``cpp/tests/golden/basic_registry.json``."""
    code = generate_bundle(BASIC_REGISTRY_PATH)
    mod_path = tmp_path / f"{module_name}.py"
    mod_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)
    return mod


def type_spec(
    name: str,
    *,
    cpp_type: str | None = None,
    kind: TypeKind = "builtin",
    fields: tuple[tuple[str, str], ...] = (),
    has_cleanup: bool = False,
) -> TypeSpec:
    return TypeSpec(
        name=name,
        cpp_type=cpp_type or name,
        kind=kind,
        fields=tuple(TypeFieldSpec(name=fn, type=ft) for fn, ft in fields),
        has_cleanup=has_cleanup,
    )


def port(
    name: str,
    access: PortAccess,
    kind: PortKind,
    type_name: str,
    *,
    ndim: int | None = None,
    dims: tuple[int | None, ...] | None = None,
    ephemeral: bool = False,
) -> PortSpec:
    return PortSpec(
        name=name,
        access=access,
        kind=kind,
        type=type_name,
        ndim=ndim,
        dims=dims,
        ephemeral=ephemeral,
    )


def method(
    kind: MethodKind,
    name: str,
    *ports: PortSpec,
    is_static: bool = True,
    event_port: str | None = None,
) -> MethodSpec:
    resolved_event_port = event_port
    if kind == "event" and resolved_event_port is None:
        for p in ports:
            if p.access == "read" and p.kind in ("event_payload", "event_tensor_payload"):
                resolved_event_port = p.name
                break
    return MethodSpec(
        kind=kind,
        name=name,
        is_static=is_static,
        event_port=resolved_event_port,
        ports=ports,
    )


def node_def(
    name: str,
    *methods: MethodSpec,
    cpp_type: str | None = None,
    has_state: bool = False,
    params: ParamsSpec | None = None,
    always_live: bool = False,
    ephemeral: bool = False,
    has_cleanup: bool = False,
) -> NodeSpec:
    return NodeSpec(
        name=name,
        cpp_type=cpp_type or f"app::{name}",
        has_state=has_state,
        params=params,
        methods=methods,
        always_live=always_live,
        ephemeral=ephemeral,
        has_cleanup=has_cleanup,
    )


def scalar_params(
    type_name: str,
    *,
    cpp_type: str | None = None,
    bounds: ParamBounds | None = None,
) -> ParamsSpec:
    cpp_defaults = {
        "f64": "double",
        "f32": "float",
        "i64": "int64_t",
        "u64": "uint64_t",
        "bool": "bool",
        "string": "std::string",
    }
    return ParamsSpec(
        cpp_type=cpp_type or cpp_defaults.get(type_name, type_name),
        type=type_name,
        bounds=bounds,
    )


def struct_params(
    cpp_type: str,
    *fields: tuple[str, str] | tuple[str, str, ParamBounds | None],
) -> ParamsSpec:
    cpp_defaults = {
        "f64": "double",
        "f32": "float",
        "i64": "std::int64_t",
        "u64": "std::uint64_t",
        "bool": "bool",
        "string": "std::string",
    }
    parsed: list[ParamFieldSpec] = []
    for item in fields:
        if len(item) == 2:
            fname, ftype = item
            parsed.append(
                ParamFieldSpec(name=fname, type=ftype, cpp_type=cpp_defaults.get(ftype, ftype))
            )
        else:
            fname, ftype, fbounds = item
            parsed.append(
                ParamFieldSpec(
                    name=fname, type=ftype, cpp_type=cpp_defaults.get(ftype, ftype), bounds=fbounds
                )
            )
    return ParamsSpec(cpp_type=cpp_type, type="struct", fields=tuple(parsed))


def make_registry(
    *nodes: NodeSpec,
    extra_types: tuple[TypeSpec, ...] = (),
    include_defaults: bool = True,
) -> NodeRegistry:
    types: list[TypeSpec] = []
    if include_defaults:
        types.extend(
            [
                type_spec("F64", cpp_type="double", kind="builtin"),
                type_spec("I64", cpp_type="int64_t", kind="builtin"),
                type_spec("Bool", cpp_type="bool", kind="builtin"),
                type_spec("Unit", cpp_type="tapeout::Unit", kind="opaque"),
            ]
        )
    types.extend(extra_types)
    spec = RegistrySpec(
        schema_version=2,
        types=tuple(types),
        nodes=nodes,
        fingerprint="test-registry",
    )
    return index_registry(spec)
