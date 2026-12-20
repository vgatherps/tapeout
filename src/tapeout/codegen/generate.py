"""High-level codegen entrypoints (single-module bundle or split package modules)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tapeout.codegen.magic_gen import render_type_methods, resolve_magic_spec
from tapeout.codegen.magic_spec import MagicSpec, load_magic_spec
from tapeout.codegen.nodes_gen import (
    generate_nodes_code,
    render_family_types_block,
    render_node_block,
)
from tapeout.codegen.params_gen import (
    collect_param_structs,
    generate_params_code,
    render_param_struct,
)
from tapeout.codegen.registry import (
    RegistrySpec,
    load_registry,
    require_module_path,
    resolve_node_ports,
    validate_python_bindings,
)
from tapeout.codegen.types_gen import (
    generate_types_code,
    render_type_class,
    render_type_contracts_block,
)


def generate_bundle(
    source: RegistrySpec | dict[str, Any] | str | Path,
    *,
    magic: MagicSpec | None = None,
) -> str:
    """Generate a single self-contained Python module with types, param structs, and nodes."""
    if isinstance(source, RegistrySpec):
        validate_python_bindings(source)
        registry = source
    else:
        registry = load_registry(source)
    resolved_magic = resolve_magic_spec(registry, magic) if magic is not None else None

    types_by_name = registry.type_map()
    known_types = set(types_by_name)
    type_py_names = {t.name: t.python_name for t in registry.types}
    param_structs = collect_param_structs(registry)
    resolved = [(node, resolve_node_ports(node, known_types)) for node in registry.nodes]

    has_types = bool(registry.types)
    has_struct_type_nttp = any(np.is_struct for t in registry.types for np in t.nttp_params)
    has_nodes = bool(resolved)
    needs_data_of = any(bool(ports.scalar_inputs) for _, ports in resolved)
    needs_overload = resolved_magic is not None and resolved_magic.needs_overload

    header: list[str] = [
        '"""Generated Tapeout types, params, and node factories — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]

    stdlib_imports: list[str] = []
    if (
        has_types
        or param_structs
        or any(
            node.params is not None
            or any(not np_spec.is_struct for np_spec in ports.explicit_nttp_params)
            or len(ports.outputs) > 1
            for node, ports in resolved
        )
    ):
        stdlib_imports.append("import builtins as _to_b")
    if param_structs or has_struct_type_nttp:
        stdlib_imports.append("from typing import Any as _to_Any")
    if has_types:
        stdlib_imports.append("from typing import Generic as _to_Generic")
        stdlib_imports.append("from typing import cast as _to_cast")
    if needs_overload:
        stdlib_imports.append("from typing import overload as _to_overload")
    if stdlib_imports:
        header.append("")
        header.extend(stdlib_imports)

    third_party: list[str] = []
    if param_structs:
        third_party.append("import pydantic as _to_pydantic")
    if has_types:
        third_party.append("from typing_extensions import TypeVar as _to_TypeVar")
    if third_party:
        header.append("")
        header.extend(third_party)

    local_imports: list[str] = []
    if has_types or has_nodes:
        local_imports.append("import tapeout as _to")
    if has_types or has_nodes or param_structs:
        local_imports.append("import tapeout.codegen.runtime as _to_rt")
    if needs_data_of:
        local_imports.append("from tapeout.ir.refs import data_of as _to_data_of")
    if has_types:
        local_imports.append("from tapeout.ir.tags import Tags as _to_Tags")
        local_imports.append("from tapeout.registry.structural import ValueType as _to_ValueType")
    if local_imports:
        header.append("")
        header.extend(local_imports)

    preamble = [f'REGISTRY_HASH = "{registry.fingerprint}"']
    if has_types:
        preamble.append(
            '_to_L = _to_TypeVar("_to_L", covariant=True, bound=_to.Value, default=_to.Value)'
        )

    body_blocks = ["\n".join(preamble)]
    all_exports: list[str] = ["REGISTRY_HASH"]

    for spec in registry.types:
        methods_code = (
            render_type_methods(spec.name, resolved_magic) if resolved_magic is not None else ""
        )
        body_blocks.append(render_type_class(spec, type_py_names, methods_code=methods_code))
        all_exports.append(spec.python_name)

    if has_types:
        body_blocks.append(render_type_contracts_block(registry))
    elif has_nodes:
        body_blocks.append("_to_TYPE_CONTRACTS = _to_rt.precompute_type_contracts(())")

    for pspec in param_structs:
        body_blocks.append(render_param_struct(pspec))
        all_exports.append(pspec.python_struct_name)

    if has_nodes:
        body_blocks.append(render_family_types_block(registry))

    for node, ports in resolved:
        code, exports = render_node_block(node, ports, type_py_names, types_by_name)
        body_blocks.append(code)
        all_exports.extend(exports)

    body_blocks.append(
        "\n".join(["__all__ = [", *(f'    "{name}",' for name in sorted(all_exports)), "]"])
    )
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body_blocks) + "\n"


def generate_split_init_code(registry: RegistrySpec) -> str:
    """Generate ``__init__.py`` re-exporting symbols from split types/params/nodes modules."""
    validate_python_bindings(registry)
    known_types = {t.name for t in registry.types}
    type_names = sorted(t.python_name for t in registry.types)
    param_names = sorted(s.python_struct_name for s in collect_param_structs(registry))

    node_names: list[str] = []
    for node in registry.nodes:
        node_names.append(node.name)
        ports = resolve_node_ports(node, known_types)
        if len(ports.outputs) > 1:
            node_names.append(f"{node.name}Outputs")
    node_names.sort()

    header = [
        '"""Generated Tapeout package exports — DO NOT EDIT."""',
        "",
        "from __future__ import annotations",
    ]
    rel_imports: list[str] = []
    if node_names:
        rel_imports.extend(["from .nodes import (", *(f"    {n}," for n in node_names), ")"])
    if param_names:
        rel_imports.extend(["from .params import (", *(f"    {n}," for n in param_names), ")"])
    if type_names:
        rel_imports.extend(["from .types import (", *(f"    {n}," for n in type_names), ")"])
    if rel_imports:
        header.append("")
        header.extend(rel_imports)

    all_exports = sorted(["REGISTRY_HASH", *type_names, *param_names, *node_names])
    body = [
        f'REGISTRY_HASH = "{registry.fingerprint}"',
        "\n".join(["__all__ = [", *(f'    "{n}",' for n in all_exports), "]"]),
    ]
    return "\n".join(header) + "\n\n" + "\n\n\n".join(body) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tapeout.codegen",
        description=(
            "Generate typed Python value types, param structs, and nodes from registry JSON."
        ),
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="-",
        help="Path to registry JSON file (default: '-' for stdin).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output Python file path for single-module bundle (default: stdout).",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="Write split __init__.py, types.py, params.py, and nodes.py into this directory.",
    )
    parser.add_argument(
        "--package",
        default=None,
        help="Package prefix for split-mode imports (e.g. 'my_lib'; default: relative imports).",
    )
    parser.add_argument(
        "--magic",
        action="append",
        default=None,
        help="MagicSpec reference ('path/to/spec.py:SPEC' or 'pkg.mod:SPEC'); repeatable.",
    )
    args = parser.parse_args(argv)

    if args.output is not None and args.split_dir is not None:
        parser.error("cannot combine --output and --split-dir")
    if args.package is not None:
        require_module_path(args.package, context="--package")

    raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    registry = load_registry(raw)
    magic = (
        MagicSpec.merge(*(load_magic_spec(ref) for ref in args.magic))
        if args.magic
        else None
    )

    if args.split_dir is not None:
        out_dir: Path = args.split_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        types_mod = f"{args.package}.types" if args.package else ".types"
        params_mod = f"{args.package}.params" if args.package else ".params"
        (out_dir / "__init__.py").write_text(generate_split_init_code(registry), encoding="utf-8")
        (out_dir / "types.py").write_text(
            generate_types_code(registry, magic=magic),
            encoding="utf-8",
        )
        (out_dir / "params.py").write_text(generate_params_code(registry), encoding="utf-8")
        (out_dir / "nodes.py").write_text(
            generate_nodes_code(registry, types_module=types_mod, params_module=params_mod),
            encoding="utf-8",
        )
        return 0

    code = generate_bundle(registry, magic=magic)
    if args.output is None or args.output == "-":
        sys.stdout.write(code)
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(code, encoding="utf-8")
    return 0
