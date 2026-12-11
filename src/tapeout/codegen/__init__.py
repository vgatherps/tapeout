"""Template-based Python codegen from C++20 Tapeout registry JSON."""

from tapeout.codegen.generate import generate_bundle
from tapeout.codegen.nodes_gen import generate_nodes_code
from tapeout.codegen.params_gen import generate_params_code
from tapeout.codegen.registry import (
    MethodSpec,
    NodeSpec,
    ParamFieldSpec,
    ParamsSpec,
    PortSpec,
    RegistrySpec,
    ResolvedNodePorts,
    TypeFieldSpec,
    TypeSpec,
    load_registry,
    resolve_node_ports,
)
from tapeout.codegen.types_gen import generate_types_code

__all__ = [
    "MethodSpec",
    "NodeSpec",
    "ParamFieldSpec",
    "ParamsSpec",
    "PortSpec",
    "RegistrySpec",
    "ResolvedNodePorts",
    "TypeFieldSpec",
    "TypeSpec",
    "generate_bundle",
    "generate_nodes_code",
    "generate_params_code",
    "generate_types_code",
    "load_registry",
    "resolve_node_ports",
]
