"""Template-based Python codegen from C++20 Tapeout registry JSON."""

from tapeout.codegen.generate import generate_bundle
from tapeout.codegen.magic_gen import ResolvedMagicSpec, resolve_magic_spec
from tapeout.codegen.magic_spec import (
    CallableTarget,
    LiteralSpec,
    MagicSpec,
    NodeTarget,
    OpMethod,
    OpOverload,
    binary_op,
    load_magic_spec,
    unary_op,
)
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
    "CallableTarget",
    "LiteralSpec",
    "MagicSpec",
    "MethodSpec",
    "NodeSpec",
    "NodeTarget",
    "OpMethod",
    "OpOverload",
    "ParamFieldSpec",
    "ParamsSpec",
    "PortSpec",
    "RegistrySpec",
    "ResolvedMagicSpec",
    "ResolvedNodePorts",
    "TypeFieldSpec",
    "TypeSpec",
    "binary_op",
    "generate_bundle",
    "generate_nodes_code",
    "generate_params_code",
    "generate_types_code",
    "load_magic_spec",
    "load_registry",
    "resolve_magic_spec",
    "resolve_node_ports",
    "unary_op",
]
