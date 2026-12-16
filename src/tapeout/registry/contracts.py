"""Semantic declaration contracts carried by graphs and verified structurally at prep.

Graphs built through generated Python bindings record the semantic contract of each used
value family and node family. At graph preparation, ``verify_family_contracts`` compares
those originating declarations against the independently supplied C++ registry dump —
catching stale bindings (e.g. reordered template parameters) without invalidating graphs
when unrelated nodes or docstrings change.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from tapeout.registry.schema import (
    MethodSpec,
    NodeSpec,
    NttpParamSpec,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistrySpec,
    TypeArgLiteral,
    TypeArgParam,
    TypeArgSpec,
    TypeSpec,
)
from tapeout.registry.structural import exact_wire_equal

# Non-semantic metadata excluded from contract identity and comparison.
NON_SEMANTIC_CONTRACT_FIELDS = frozenset({"doc", "cpp_header"})

# Contracts reuse the authoritative registry schema models directly (with doc/cpp_header stripped)
# so any semantic field added to schema.py is automatically carried and verified.
type ParamFieldContract = ParamFieldSpec
type ParamsContract = ParamsSpec
type NttpParamContract = NttpParamSpec
type PortContract = PortSpec
type MethodContract = MethodSpec
type ValueFamilyContract = TypeSpec
type NodeFamilyContract = NodeSpec


def _strip_schema_metadata(obj: Any) -> Any:
    """Strip non-semantic metadata only from schema models, never from literal struct payloads."""
    if isinstance(obj, BaseModel):
        # TypeArgParam / TypeArgLiteral hold no non-semantic metadata; preserve them verbatim.
        if isinstance(obj, (TypeArgParam, TypeArgLiteral)):
            return obj
        updates: dict[str, Any] = {}
        for fname in type(obj).model_fields:
            val = getattr(obj, fname)
            if fname in NON_SEMANTIC_CONTRACT_FIELDS:
                if val is not None:
                    updates[fname] = None
            else:
                stripped = _strip_schema_metadata(val)
                if stripped is not val:
                    updates[fname] = stripped
        return obj.model_copy(update=updates) if updates else obj
    if isinstance(obj, tuple):
        items = tuple(_strip_schema_metadata(item) for item in obj)
        return items if any(a is not b for a, b in zip(items, obj, strict=True)) else obj
    if isinstance(obj, list):
        items_l = [_strip_schema_metadata(item) for item in obj]
        return items_l if any(a is not b for a, b in zip(items_l, obj, strict=True)) else obj
    return obj


def _semantic_wire(spec: TypeSpec | NodeSpec) -> dict[str, Any]:
    stripped = _strip_schema_metadata(spec)
    assert isinstance(stripped, BaseModel)
    return stripped.model_dump(mode="python", by_alias=True, exclude_none=True)


def _bounds_equal(a: ParamBounds | None, b: ParamBounds | None) -> bool:
    if a is None or b is None:
        return a is b
    return (
        exact_wire_equal(a.min_inc, b.min_inc)
        and exact_wire_equal(a.min_exc, b.min_exc)
        and exact_wire_equal(a.max_inc, b.max_inc)
        and exact_wire_equal(a.max_exc, b.max_exc)
        and a.non_empty == b.non_empty
        and exact_wire_equal(a.allowed_values, b.allowed_values)
    )


def _format_bounds(bounds: ParamBounds | None) -> str:
    if bounds is None:
        return "none"
    d = bounds.model_dump(mode="python", exclude_none=True)
    if not d.get("non_empty"):
        d.pop("non_empty", None)
    return repr(d) if d else "none"


def _type_args_equal(a: Sequence[TypeArgSpec], b: Sequence[TypeArgSpec]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if type(x) is not type(y):
            return False
        if x.value != y.value:
            return False
    return True


def _format_type_args(args: Sequence[TypeArgSpec]) -> str:
    if not args:
        return "[]"
    parts = [
        f"parameter={a.value!r}" if isinstance(a, TypeArgParam) else f"literal={a.value!r}"
        for a in args
    ]
    return "[" + ", ".join(parts) + "]"


def extract_type_contract(spec: TypeSpec) -> ValueFamilyContract:
    """Extract the semantic contract from a registered ``TypeSpec`` (ignoring docs/headers)."""
    stripped = _strip_schema_metadata(spec)
    assert isinstance(stripped, TypeSpec)
    return stripped


def extract_node_contract(spec: NodeSpec) -> NodeFamilyContract:
    """Extract the semantic contract from a registered ``NodeSpec`` (ignoring docs/headers)."""
    stripped = _strip_schema_metadata(spec)
    assert isinstance(stripped, NodeSpec)
    return stripped


@dataclass(frozen=True, slots=True)
class GraphContracts:
    """Immutable collection of originating family contracts carried by a graph."""

    types: Mapping[str, ValueFamilyContract] = MappingProxyType({})
    nodes: Mapping[str, NodeFamilyContract] = MappingProxyType({})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "types", MappingProxyType({k: self.types[k] for k in sorted(self.types)})
        )
        object.__setattr__(
            self, "nodes", MappingProxyType({k: self.nodes[k] for k in sorted(self.nodes)})
        )

    @property
    def is_empty(self) -> bool:
        return not self.types and not self.nodes

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.types:
            out["types"] = {k: _semantic_wire(v) for k, v in self.types.items()}
        if self.nodes:
            out["nodes"] = {k: _semantic_wire(v) for k, v in self.nodes.items()}
        return out

    @classmethod
    def from_wire(cls, raw: Mapping[str, Any]) -> GraphContracts:
        allowed = {"types", "nodes"}
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise ValueError(f"contracts contains unexpected keys: {extra}")
        types: dict[str, ValueFamilyContract] = {}
        raw_types = raw.get("types", {})
        if not isinstance(raw_types, Mapping):
            raise ValueError(f"contracts.types must be an object, got {type(raw_types).__name__}")
        for k, v in raw_types.items():
            c = extract_type_contract(TypeSpec.model_validate(v))
            if c.name != k:
                raise ValueError(f"contracts.types[{k!r}] name mismatch: {c.name!r}")
            types[k] = c
        nodes: dict[str, NodeFamilyContract] = {}
        raw_nodes = raw.get("nodes", {})
        if not isinstance(raw_nodes, Mapping):
            raise ValueError(f"contracts.nodes must be an object, got {type(raw_nodes).__name__}")
        for k, v in raw_nodes.items():
            nc = extract_node_contract(NodeSpec.model_validate(v))
            if nc.name != k:
                raise ValueError(f"contracts.nodes[{k!r}] name mismatch: {nc.name!r}")
            nodes[k] = nc
        return cls(types=types, nodes=nodes)


class ContractMismatchError(ValueError):
    """Raised when a graph's originating contract disagrees with the compiler's C++ registry."""


def _diff_param_fields(
    expected: Sequence[ParamFieldSpec],
    actual: Sequence[ParamFieldSpec],
    *,
    prefix: str,
) -> list[str]:
    diffs: list[str] = []
    if len(expected) != len(actual):
        diffs.append(
            f"{prefix} field count: expected {len(expected)} "
            f"({[f.name for f in expected]}), found {len(actual)} ({[f.name for f in actual]})"
        )
        return diffs
    for idx, (ef, af) in enumerate(zip(expected, actual, strict=True)):
        if ef.name != af.name or ef.type != af.type:
            diffs.append(
                f"{prefix} field {idx}: expected {ef.name} ({ef.type}), found {af.name} ({af.type})"
            )
            continue
        if ef.cpp_type != af.cpp_type:
            diffs.append(
                f"{prefix} field {ef.name!r} cpp_type: expected {ef.cpp_type!r}, "
                f"found {af.cpp_type!r}"
            )
        if not _bounds_equal(ef.bounds, af.bounds):
            diffs.append(
                f"{prefix} field {ef.name!r} bounds: expected {_format_bounds(ef.bounds)}, "
                f"found {_format_bounds(af.bounds)}"
            )
    return diffs


def _diff_nttp_params(
    expected: Sequence[NttpParamContract],
    actual: Sequence[NttpParamContract],
    *,
    include_source: bool,
) -> list[str]:
    diffs: list[str] = []
    if len(expected) != len(actual):
        diffs.append(
            f"parameter count: expected {len(expected)} ({[p.name for p in expected]}), "
            f"found {len(actual)} ({[p.name for p in actual]})"
        )
        return diffs
    for idx, (ep, ap) in enumerate(zip(expected, actual, strict=True)):
        exp_src = f", {ep.source}" if include_source and ep.source else ""
        act_src = f", {ap.source}" if include_source and ap.source else ""
        if ep.name != ap.name or ep.type != ap.type or (include_source and ep.source != ap.source):
            diffs.append(
                f"parameter {idx}: expected {ep.name} ({ep.type}{exp_src}), "
                f"found {ap.name} ({ap.type}{act_src})"
            )
            continue
        if ep.cpp_type != ap.cpp_type:
            diffs.append(
                f"parameter {idx} ({ep.name}): expected cpp_type {ep.cpp_type!r}, "
                f"found {ap.cpp_type!r}"
            )
        if not _bounds_equal(ep.bounds, ap.bounds):
            diffs.append(
                f"parameter {idx} ({ep.name}) bounds: expected {_format_bounds(ep.bounds)}, "
                f"found {_format_bounds(ap.bounds)}"
            )
        diffs.extend(
            _diff_param_fields(ep.fields, ap.fields, prefix=f"parameter {idx} ({ep.name}) struct")
        )
    return diffs


def diff_type_contract(expected: ValueFamilyContract, actual_spec: TypeSpec) -> list[str]:
    """Compare an expected ``ValueFamilyContract`` against an independently loaded ``TypeSpec``."""
    actual = extract_type_contract(actual_spec)
    diffs: list[str] = []
    if expected.cpp_type != actual.cpp_type:
        diffs.append(f"cpp_type: expected {expected.cpp_type!r}, found {actual.cpp_type!r}")
    if expected.kind != actual.kind:
        diffs.append(f"kind: expected {expected.kind!r}, found {actual.kind!r}")
    if expected.copy_assignable != actual.copy_assignable:
        diffs.append(
            f"copy_assignable: expected {expected.copy_assignable}, found {actual.copy_assignable}"
        )
    if expected.has_cleanup != actual.has_cleanup:
        diffs.append(f"has_cleanup: expected {expected.has_cleanup}, found {actual.has_cleanup}")
    diffs.extend(_diff_nttp_params(expected.nttp_params, actual.nttp_params, include_source=False))
    if expected.fields != actual.fields:
        exp_f = [(f.name, f.type) for f in expected.fields]
        act_f = [(f.name, f.type) for f in actual.fields]
        diffs.append(f"struct fields: expected {exp_f!r}, found {act_f!r}")
    if not diffs:
        exp_wire, act_wire = _semantic_wire(expected), _semantic_wire(actual)
        if not exact_wire_equal(exp_wire, act_wire):
            diffs.append(f"semantic declaration changed: expected {exp_wire!r}, found {act_wire!r}")
    return diffs


def diff_node_contract(expected: NodeFamilyContract, actual_spec: NodeSpec) -> list[str]:
    """Compare an expected ``NodeFamilyContract`` against an independently loaded ``NodeSpec``."""
    actual = extract_node_contract(actual_spec)
    diffs: list[str] = []
    if expected.cpp_type != actual.cpp_type:
        diffs.append(f"cpp_type: expected {expected.cpp_type!r}, found {actual.cpp_type!r}")
    if expected.has_state != actual.has_state:
        diffs.append(f"has_state: expected {expected.has_state}, found {actual.has_state}")
    diffs.extend(_diff_nttp_params(expected.nttp_params, actual.nttp_params, include_source=True))

    if (expected.params is None) != (actual.params is None):
        diffs.append(
            f"runtime params: expected {'present' if expected.params else 'absent'}, "
            f"found {'present' if actual.params else 'absent'}"
        )
    elif expected.params is not None and actual.params is not None:
        ep, ap = expected.params, actual.params
        if ep.type != ap.type or ep.cpp_type != ap.cpp_type:
            diffs.append(
                f"runtime params: expected {ep.type} ({ep.cpp_type}), "
                f"found {ap.type} ({ap.cpp_type})"
            )
        if not _bounds_equal(ep.bounds, ap.bounds):
            diffs.append(
                f"runtime params bounds: expected {_format_bounds(ep.bounds)}, "
                f"found {_format_bounds(ap.bounds)}"
            )
        diffs.extend(_diff_param_fields(ep.fields, ap.fields, prefix="runtime params"))

    if len(expected.methods) != len(actual.methods):
        diffs.append(
            f"method count: expected {len(expected.methods)} "
            f"({[m.name for m in expected.methods]}), found {len(actual.methods)} "
            f"({[m.name for m in actual.methods]})"
        )
        return diffs

    for m_idx, (em, am) in enumerate(zip(expected.methods, actual.methods, strict=True)):
        if (
            em.kind != am.kind
            or em.name != am.name
            or em.is_static != am.is_static
            or em.event_port != am.event_port
        ):
            diffs.append(
                f"method {m_idx}: expected {em.kind} {em.name!r} "
                f"(static={em.is_static}, event_port={em.event_port!r}), "
                f"found {am.kind} {am.name!r} "
                f"(static={am.is_static}, event_port={am.event_port!r})"
            )
            continue
        if len(em.ports) != len(am.ports):
            diffs.append(
                f"method {m_idx} ({em.name!r}) port count: expected {len(em.ports)} "
                f"({[p.name for p in em.ports]}), found {len(am.ports)} "
                f"({[p.name for p in am.ports]})"
            )
            continue
        for p_idx, (ep_port, ap_port) in enumerate(zip(em.ports, am.ports, strict=True)):
            plabel = f"method {m_idx} ({em.name!r}) port {p_idx} ({ep_port.name!r})"
            if (
                ep_port.name != ap_port.name
                or ep_port.access != ap_port.access
                or ep_port.kind != ap_port.kind
                or ep_port.type != ap_port.type
                or ep_port.ephemeral != ap_port.ephemeral
                or ep_port.immutable != ap_port.immutable
            ):
                diffs.append(
                    f"{plabel}: expected {ep_port.access} {ep_port.kind} {ep_port.name!r}: "
                    f"{ep_port.type} (ephemeral={ep_port.ephemeral}, "
                    f"immutable={ep_port.immutable}), found {ap_port.access} {ap_port.kind} "
                    f"{ap_port.name!r}: {ap_port.type} (ephemeral={ap_port.ephemeral}, "
                    f"immutable={ap_port.immutable})"
                )
                continue
            if not _type_args_equal(ep_port.type_args, ap_port.type_args):
                diffs.append(
                    f"{plabel} type_args: expected {_format_type_args(ep_port.type_args)}, "
                    f"found {_format_type_args(ap_port.type_args)}"
                )
            if ep_port.ndim != ap_port.ndim or ep_port.dims != ap_port.dims:
                diffs.append(
                    f"{plabel} shape: expected ndim={ep_port.ndim} dims={ep_port.dims!r}, "
                    f"found ndim={ap_port.ndim} dims={ap_port.dims!r}"
                )
    if not diffs:
        exp_wire, act_wire = _semantic_wire(expected), _semantic_wire(actual)
        if not exact_wire_equal(exp_wire, act_wire):
            diffs.append(f"semantic declaration changed: expected {exp_wire!r}, found {act_wire!r}")
    return diffs


def verify_family_contracts(
    contracts: GraphContracts,
    registry: RegistrySpec,
    *,
    used_types: Collection[str],
    used_nodes: Collection[str],
    require_all: bool = False,
) -> None:
    """Verify every used value and node family contract against ``registry``.

    Unrelated declarations added to ``registry`` (or unused contracts) are ignored.
    Raises ``ContractMismatchError`` with actionable expected-vs-actual diagnostics on drift.
    """
    types_by_name = registry.type_map()
    nodes_by_name = {n.name: n for n in registry.nodes}

    blocks: list[str] = []

    for tname in sorted(set(used_types)):
        expected_t = contracts.types.get(tname)
        if expected_t is None:
            if require_all:
                blocks.append(f"Missing contract: value family {tname!r}")
            continue
        actual_t = types_by_name.get(tname)
        if actual_t is None:
            blocks.append(
                f"Template contract mismatch: value family {tname!r}\n"
                f"  family is no longer present in the compiler registry\n"
                f"  regenerate Python bindings against the current registry"
            )
            continue
        diffs = diff_type_contract(expected_t, actual_t)
        if diffs:
            heading = (
                f"Template contract mismatch: value family {tname!r}"
                if (expected_t.nttp_params or actual_t.nttp_params)
                else f"Contract mismatch: value type {tname!r}"
            )
            body = "\n".join(f"  {d}" for d in diffs)
            blocks.append(
                f"{heading}\n{body}\n  regenerate Python bindings against the current registry"
            )

    for nname in sorted(set(used_nodes)):
        expected_n = contracts.nodes.get(nname)
        if expected_n is None:
            if require_all:
                blocks.append(f"Missing contract: node family {nname!r}")
            continue
        actual_n = nodes_by_name.get(nname)
        if actual_n is None:
            blocks.append(
                f"Template contract mismatch: node family {nname!r}\n"
                f"  family is no longer present in the compiler registry\n"
                f"  regenerate Python bindings against the current registry"
            )
            continue
        diffs = diff_node_contract(expected_n, actual_n)
        if diffs:
            heading = (
                f"Template contract mismatch: node family {nname!r}"
                if (expected_n.nttp_params or actual_n.nttp_params)
                else f"Contract mismatch: node {nname!r}"
            )
            body = "\n".join(f"  {d}" for d in diffs)
            blocks.append(
                f"{heading}\n{body}\n  regenerate Python bindings against the current registry"
            )

    if blocks:
        raise ContractMismatchError("\n\n".join(blocks))
