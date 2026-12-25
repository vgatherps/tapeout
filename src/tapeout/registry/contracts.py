"""Semantic declaration contracts carried by graphs and verified structurally at prep.

Graphs built through generated Python bindings record the semantic contract of each used
value family and node family. At graph preparation, ``verify_family_contracts`` compares
those originating declarations against the independently supplied C++ registry dump —
catching stale bindings (e.g. reordered template parameters) without invalidating graphs
when unrelated nodes or docstrings change.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from tapeout.registry.schema import NodeSpec, RegistrySpec, TypeSpec
from tapeout.registry.structural import exact_wire_equal

# Non-semantic metadata excluded from contract identity and comparison.
NON_SEMANTIC_CONTRACT_FIELDS = frozenset({"doc", "cpp_header"})

# Contracts reuse the authoritative registry schema models directly (with doc/cpp_header stripped)
# so any semantic field added to schema.py is automatically carried and verified.
type ValueFamilyContract = TypeSpec
type NodeFamilyContract = NodeSpec


def _strip_schema_metadata(obj: Any) -> Any:
    """Strip non-semantic metadata only from schema models, never from literal struct payloads."""
    if isinstance(obj, BaseModel):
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
    return obj


def _semantic_wire(spec: TypeSpec | NodeSpec) -> dict[str, Any]:
    stripped = _strip_schema_metadata(spec)
    assert isinstance(stripped, BaseModel)
    return stripped.model_dump(mode="python", by_alias=True, exclude_none=True)


def _first_difference(expected: Any, actual: Any, path: str = "") -> str | None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            field = f"{path}.{key}" if path else key
            if key not in expected:
                return f"{field}: expected <missing>, found {actual[key]!r}"
            if key not in actual:
                return f"{field}: expected {expected[key]!r}, found <missing>"
            if diff := _first_difference(expected[key], actual[key], field):
                return diff
    elif isinstance(expected, (tuple, list)) and type(expected) is type(actual):
        for i, (old, new) in enumerate(zip(expected, actual, strict=False)):
            if diff := _first_difference(old, new, f"{path}[{i}]"):
                return diff
        if len(expected) != len(actual):
            return f"{path} length: expected {len(expected)}, found {len(actual)}"
    elif not exact_wire_equal(expected, actual):
        return f"{path}: expected {expected!r}, found {actual!r}"
    return None


def _contract_difference(expected: TypeSpec | NodeSpec, actual: TypeSpec | NodeSpec) -> str | None:
    if expected is actual:
        return None
    return _first_difference(_semantic_wire(expected), _semantic_wire(actual))


def extract_type_contract(spec: TypeSpec) -> ValueFamilyContract:
    """Extract the semantic contract from a registered ``TypeSpec`` (ignoring docs/headers)."""
    stripped = _strip_schema_metadata(spec)
    assert isinstance(stripped, TypeSpec)
    return stripped


def _transitive_type_contracts(
    root: str, extracted: Mapping[str, TypeSpec]
) -> tuple[TypeSpec, ...]:
    # Compare parents before children so a changed field identifies the new dependency.
    seen: dict[str, TypeSpec] = {}
    pending = [root]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen[name] = spec = extracted[name]
        for field in reversed(spec.fields):
            if field.type not in seen:
                pending.append(field.type)
    return tuple(seen.values())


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
    blocks: list[str] = []

    def check(
        kind: str,
        used: Collection[str],
        recorded: Mapping[str, TypeSpec | NodeSpec],
        current: Mapping[str, TypeSpec | NodeSpec],
    ) -> None:
        for name in sorted(set(used)):
            expected = recorded.get(name)
            if expected is None:
                if require_all:
                    blocks.append(f"Missing contract: {kind} family {name!r}")
                continue
            actual = current.get(name)
            diff: str | None
            if actual is None:
                diff = "family is no longer present in the compiler registry"
            else:
                diff = _contract_difference(expected, actual)
                if diff is None:
                    continue
            heading = "Template contract" if expected.nttp_params else "Contract"
            blocks.append(
                f"{heading} mismatch: {kind} family {name!r}\n  {diff}\n"
                "  regenerate Python bindings against the current registry"
            )

    check("value", used_types, contracts.types, registry.type_map())
    check("node", used_nodes, contracts.nodes, {n.name: n for n in registry.nodes})
    if blocks:
        raise ContractMismatchError("\n\n".join(blocks))
