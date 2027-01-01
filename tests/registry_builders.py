"""Build registry JSON for structural families and their contracts."""

from collections.abc import Mapping, Sequence
from typing import Any

type JsonObject = dict[str, Any]

_F64: JsonObject = {"name": "F64", "cpp_type": "double", "kind": "builtin"}
_F32: JsonObject = {"name": "F32", "cpp_type": "float", "kind": "builtin"}


def _nttp(
    name: str,
    typ: str = "u64",
    cpp_type: str = "std::size_t",
    *,
    source: str | None = None,
    cpp_header: str | None = None,
    fields: Sequence[JsonObject] | None = None,
) -> JsonObject:
    entry: JsonObject = {"name": name, "cpp_type": cpp_type, "type": typ}
    if source is not None:
        entry["source"] = source
    if cpp_header is not None:
        entry["cpp_header"] = cpp_header
    if fields is not None:
        entry["fields"] = list(fields)
    return entry


def _port(
    name: str,
    access: str = "read",
    typ: str = "F64",
    *,
    kind: str = "scalar",
    immutable: bool = False,
    type_args: Sequence[JsonObject] | None = None,
    ndim: int | None = None,
    dims: Sequence[str | int | None] | None = None,
) -> JsonObject:
    port: JsonObject = {"name": name, "access": access, "kind": kind, "type": typ}
    if immutable:
        port["immutable"] = True
    if type_args is not None:
        port["type_args"] = list(type_args)
    if ndim is not None:
        port["ndim"] = ndim
    if dims is not None:
        port["dims"] = list(dims)
    return port


def _param_ref(name: str) -> JsonObject:
    return {"kind": "parameter", "value": name}


def _lit(kind: str, value: object) -> JsonObject:
    return {"kind": "literal", "value": {"kind": kind, "value": value}}


def _opaque(
    name: str,
    nttp_params: Sequence[JsonObject] = (),
    *,
    cpp_type: str | None = None,
    cpp_header: str = "nodes/vec.hpp",
    doc: str | None = None,
) -> JsonObject:
    entry: JsonObject = {
        "name": name,
        "cpp_type": cpp_type or f"app::{name}",
        "cpp_header": cpp_header,
        "kind": "opaque",
    }
    if nttp_params:
        entry["nttp_params"] = list(nttp_params)
    if doc is not None:
        entry["doc"] = doc
    return entry


def _struct_type(
    name: str,
    fields: Sequence[JsonObject],
    *,
    cpp_type: str | None = None,
    cpp_header: str = "p.hpp",
) -> JsonObject:
    return {
        "name": name,
        "cpp_type": cpp_type or f"app::{name}",
        "cpp_header": cpp_header,
        "kind": "struct",
        "fields": list(fields),
    }


def _compute(
    name: str,
    *ports: JsonObject,
    nttp_params: Sequence[JsonObject] = (),
    params: JsonObject | None = None,
    extra_methods: Sequence[JsonObject] = (),
    has_state: bool = False,
    cpp_type: str | None = None,
    cpp_header: str = "nodes/vec.hpp",
    doc: str | None = None,
    always_live: bool = False,
    method_kind: str = "compute",
    method_name: str = "compute",
) -> JsonObject:
    methods: list[JsonObject] = [
        *extra_methods,
        {
            "kind": method_kind,
            "name": method_name,
            "is_static": not has_state,
            "ports": list(ports),
        },
    ]
    entry: JsonObject = {
        "name": name,
        "cpp_type": cpp_type or f"app::{name}",
        "cpp_header": cpp_header,
        "has_state": has_state,
        "methods": methods,
    }
    if nttp_params:
        entry["nttp_params"] = list(nttp_params)
    if params is not None:
        entry["params"] = params
    if doc is not None:
        entry["doc"] = doc
    if always_live:
        entry["always_live"] = True
    return entry


def _init_node(
    name: str,
    *ports: JsonObject,
    nttp_params: Sequence[JsonObject] = (),
    params: JsonObject | None = None,
    cpp_type: str | None = None,
    cpp_header: str = "tapeout/constant.hpp",
) -> JsonObject:
    return _compute(
        name,
        *ports,
        nttp_params=nttp_params,
        params=params,
        cpp_type=cpp_type,
        cpp_header=cpp_header,
        method_kind="init",
        method_name="init",
    )


def _registry(
    *,
    types: Sequence[JsonObject] = (),
    nodes: Sequence[JsonObject] = (),
    include_f64: bool = True,
    include_f32: bool = False,
    extra: Mapping[str, object] | None = None,
) -> JsonObject:
    all_types: list[JsonObject] = []
    if include_f64:
        all_types.append(_F64)
    if include_f32:
        all_types.append(_F32)
    all_types.extend(types)
    payload: JsonObject = {"schema_version": 2, "types": all_types, "nodes": list(nodes)}
    if extra is not None:
        payload.update(extra)
    return payload
