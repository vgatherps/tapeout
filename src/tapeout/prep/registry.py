"""Thin immutable planner lookup indexes over ``tapeout.registry.RegistrySpec``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tapeout.registry import (
    SUPPORTED_SCHEMA_VERSION,
    MethodKind,
    MethodSpec,
    NodeSpec,
    NttpParamSpec,
    ParamBounds,
    ParamFieldSpec,
    ParamsSpec,
    PortAccess,
    PortKind,
    PortSpec,
    RegistryError,
    RegistrySpec,
    TypeFieldSpec,
    TypeKind,
    TypeSpec,
    load_registry_schema,
)


@dataclass(frozen=True, slots=True)
class TypeDef:
    """Indexed value type definition with O(1) struct field lookup."""

    spec: TypeSpec
    _fields_by_name: Mapping[str, TypeFieldSpec] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_fields_by_name",
            MappingProxyType({f.name: f for f in self.spec.fields}),
        )

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def cpp_type(self) -> str:
        return self.spec.cpp_type

    @property
    def kind(self) -> TypeKind:
        return self.spec.kind

    @property
    def fields(self) -> tuple[TypeFieldSpec, ...]:
        return self.spec.fields

    @property
    def has_cleanup(self) -> bool:
        return self.spec.has_cleanup

    def get_field(self, name: str) -> TypeFieldSpec | None:
        """Return the field matching ``name``, or None if absent."""
        return self._fields_by_name.get(name)


@dataclass(frozen=True, slots=True)
class NodeDef:
    """Indexed node definition with precomputed O(1) method and port lookup tables."""

    spec: NodeSpec
    _init_method: MethodSpec | None = field(init=False, repr=False, compare=False)
    _compute_method: MethodSpec | None = field(init=False, repr=False, compare=False)
    _cleanup_method: MethodSpec | None = field(init=False, repr=False, compare=False)
    _event_methods: tuple[MethodSpec, ...] = field(init=False, repr=False, compare=False)
    _event_methods_by_port: Mapping[str, MethodSpec] = field(init=False, repr=False, compare=False)
    _read_ports: Mapping[str, PortSpec] = field(init=False, repr=False, compare=False)
    _write_ports: Mapping[str, PortSpec] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        init_m: MethodSpec | None = None
        compute_m: MethodSpec | None = None
        cleanup_m: MethodSpec | None = None
        event_ms: list[MethodSpec] = []
        event_by_port: dict[str, MethodSpec] = {}
        read_ports: dict[str, PortSpec] = {}
        write_ports: dict[str, PortSpec] = {}

        for method in self.spec.methods:
            if method.kind == "init":
                init_m = method
            elif method.kind == "compute":
                compute_m = method
            elif method.kind == "cleanup":
                cleanup_m = method
            elif method.kind == "event":
                event_ms.append(method)
                if method.event_port is not None:
                    event_by_port[method.event_port] = method

            for port in method.ports:
                if port.access == "read":
                    read_ports.setdefault(port.name, port)
                else:
                    write_ports.setdefault(port.name, port)

        object.__setattr__(self, "_init_method", init_m)
        object.__setattr__(self, "_compute_method", compute_m)
        object.__setattr__(self, "_cleanup_method", cleanup_m)
        object.__setattr__(self, "_event_methods", tuple(event_ms))
        object.__setattr__(self, "_event_methods_by_port", MappingProxyType(event_by_port))
        object.__setattr__(self, "_read_ports", MappingProxyType(read_ports))
        object.__setattr__(self, "_write_ports", MappingProxyType(write_ports))

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def cpp_type(self) -> str:
        return self.spec.cpp_type

    @property
    def has_state(self) -> bool:
        return self.spec.has_state

    @property
    def params(self) -> ParamsSpec | None:
        return self.spec.params

    @property
    def has_params(self) -> bool:
        return self.spec.params is not None

    @property
    def nttp_params(self) -> tuple[NttpParamSpec, ...]:
        return self.spec.nttp_params

    def nttp_param_map(self) -> dict[str, NttpParamSpec]:
        return self.spec.nttp_param_map()

    @property
    def methods(self) -> tuple[MethodSpec, ...]:
        return self.spec.methods

    @property
    def always_live(self) -> bool:
        return self.spec.always_live

    @property
    def ephemeral(self) -> bool:
        return self.spec.ephemeral

    @property
    def has_cleanup(self) -> bool:
        return self.spec.has_cleanup

    def init_method(self) -> MethodSpec | None:
        return self._init_method

    def compute_method(self) -> MethodSpec | None:
        return self._compute_method

    def cleanup_method(self) -> MethodSpec | None:
        return self._cleanup_method

    def event_methods(self) -> tuple[MethodSpec, ...]:
        return self._event_methods

    def event_method_for_port(self, event_port: str) -> MethodSpec | None:
        return self._event_methods_by_port.get(event_port)

    def all_read_ports(self) -> Mapping[str, PortSpec]:
        return self._read_ports

    def all_write_ports(self) -> Mapping[str, PortSpec]:
        return self._write_ports

    def read_port(self, name: str) -> PortSpec | None:
        return self._read_ports.get(name)

    def write_port(self, name: str) -> PortSpec | None:
        return self._write_ports.get(name)


@dataclass(frozen=True, slots=True)
class NodeRegistry:
    """Immutable planner lookup index over a validated ``RegistrySpec``."""

    spec: RegistrySpec
    types: Mapping[str, TypeDef] = field(init=False)
    nodes: Mapping[str, NodeDef] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "types",
            MappingProxyType({t.name: TypeDef(t) for t in self.spec.types}),
        )
        object.__setattr__(
            self,
            "nodes",
            MappingProxyType({n.name: NodeDef(n) for n in self.spec.nodes}),
        )

    @property
    def fingerprint(self) -> str:
        return self.spec.fingerprint

    def get_type(self, name: str) -> TypeDef | None:
        return self.types.get(name)

    def get_node(self, name: str) -> NodeDef | None:
        return self.nodes.get(name)

    def require_type(self, name: str) -> TypeDef:
        type_def = self.types.get(name)
        if type_def is None:
            raise KeyError(f"unknown type {name!r}")
        return type_def

    def require_node(self, name: str) -> NodeDef:
        node_def = self.nodes.get(name)
        if node_def is None:
            raise KeyError(f"unknown node {name!r}")
        return node_def


def index_registry(spec: RegistrySpec) -> NodeRegistry:
    """Build a precomputed planner lookup index from a neutral ``RegistrySpec``."""
    return NodeRegistry(spec=spec)


def load_registry(source: Mapping[str, Any] | str | Path) -> NodeRegistry:
    """Parse, validate, and index a ``node_registry.json`` v2 payload for graph preparation."""
    return index_registry(load_registry_schema(source))


__all__ = [
    "SUPPORTED_SCHEMA_VERSION",
    "MethodKind",
    "MethodSpec",
    "NodeDef",
    "NodeRegistry",
    "NodeSpec",
    "ParamBounds",
    "ParamFieldSpec",
    "ParamsSpec",
    "PortAccess",
    "PortKind",
    "PortSpec",
    "RegistryError",
    "RegistrySpec",
    "TypeDef",
    "TypeFieldSpec",
    "TypeKind",
    "TypeSpec",
    "index_registry",
    "load_registry",
]
