"""Single authoritative family resolution, ValueType validation, and boundary formatting.

Shared by generated Python bindings (graph construction), ``tapeout.prep`` (graph validation),
and ``tapeout.emit`` (boundary ABI/C++ spelling). Contains zero string parsing of concrete types.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from tapeout.registry.schema import (
    NodeSpec,
    ParamsSpec,
    PortSpec,
    TypeArgParam,
    TypeSpec,
)
from tapeout.registry.structural import (
    NttpScalarKind,
    StructuralScalar,
    StructuralStruct,
    StructuralValue,
    ValueType,
    coerce_scalar_raw,
    coerce_value_type_input,
    extract_struct_fields,
)


def coerce_structural_scalar(
    value: Any,
    param_type: str,
    *,
    context: str,
    as_value_error: bool = True,
) -> StructuralScalar:
    """Validate and wrap one C++20 structural scalar NTTP argument."""
    norm = coerce_scalar_raw(
        value, param_type, context=context, as_value_error=as_value_error
    )
    return StructuralScalar(kind=cast(NttpScalarKind, param_type), value=norm)


def coerce_structural_value(
    spec: ParamsSpec,
    value: Any,
    *,
    context: str,
    as_value_error: bool = True,
) -> StructuralValue:
    """Validate and wrap a scalar or flat-struct NTTP argument against ``spec``."""
    if not spec.is_struct:
        return coerce_structural_scalar(
            value,
            spec.type,
            context=context,
            as_value_error=as_value_error,
        )

    raw_fields = extract_struct_fields(value, context=context)
    expected = {f.name: f for f in spec.fields}
    missing = [name for name in expected if name not in raw_fields]
    if missing:
        raise ValueError(f"{context}: missing NTTP struct field(s) {missing}")
    extra = sorted(set(raw_fields) - set(expected))
    if extra:
        raise ValueError(f"{context}: unexpected NTTP struct field(s) {extra}")

    coerced_fields: list[tuple[str, StructuralScalar]] = []
    for field in spec.fields:
        coerced_fields.append(
            (
                field.name,
                coerce_structural_scalar(
                    raw_fields[field.name],
                    field.type,
                    context=f"{context}.{field.name}",
                    as_value_error=as_value_error,
                ),
            )
        )
    return StructuralStruct(tuple(coerced_fields))


def build_value_type(
    type_spec: TypeSpec,
    args: Mapping[str, Any] = {},
    *,
    context: str | None = None,
    as_value_error: bool = True,
) -> ValueType:
    """Construct a validated, fully bound ``ValueType`` from named parameter arguments."""
    ctx = context or f"value type {type_spec.name!r}"
    if not type_spec.nttp_params:
        if args:
            raise ValueError(
                f"{ctx} is not parameterized, received unexpected type arg(s): "
                f"{sorted(args.keys())}"
            )
        return ValueType.plain(type_spec.name)

    expected = {p.name: p for p in type_spec.nttp_params}
    missing = [name for name in expected if name not in args]
    if missing:
        raise ValueError(f"{ctx} missing required template argument(s): {missing}")
    extra = sorted(set(args) - set(expected))
    if extra:
        raise ValueError(f"{ctx} received unexpected template argument(s): {extra}")

    bound_pairs: list[tuple[str, StructuralValue]] = []
    for p in type_spec.nttp_params:
        bound_pairs.append(
            (
                p.name,
                coerce_structural_value(
                    p,
                    args[p.name],
                    context=f"{ctx} parameter {p.name!r}",
                    as_value_error=as_value_error,
                ),
            )
        )
    return ValueType(family=type_spec.name, args=tuple(bound_pairs))


def validate_value_type(
    value_type: ValueType | str,
    types_by_name: Mapping[str, TypeSpec],
    *,
    context: str = "type",
) -> ValueType:
    """Validate a ``ValueType`` (or plain family name) against ``types_by_name``."""
    vt = coerce_value_type_input(value_type, context=context)
    type_spec = types_by_name.get(vt.family)
    if type_spec is None:
        raise ValueError(f"{context}: unknown value type {vt.family!r}")
    return build_value_type(type_spec, vt.arg_map(), context=f"{context} ({vt.family!r})")


def format_abi_type(value_type: ValueType, type_spec: TypeSpec) -> str:
    """Render the canonical ABI port type string using ``type_spec.nttp_params`` order.

    Used for the public type name in ``tapeout::abi::Port``.
    """
    if value_type.family != type_spec.name:
        raise ValueError(
            f"format_abi_type family mismatch: {value_type.family!r} vs {type_spec.name!r}"
        )
    if not type_spec.nttp_params:
        if value_type.args:
            raise ValueError(
                f"non-parameterized value type {type_spec.name!r} has unexpected args"
            )
        return type_spec.name

    bound = build_value_type(type_spec, value_type.arg_map())
    args = bound.arg_map()
    tokens: list[str] = []
    for np_spec in type_spec.nttp_params:
        val = args[np_spec.name]
        if isinstance(val, StructuralScalar):
            tokens.append(val.format_token())
        else:
            assert isinstance(val, StructuralStruct)
            fmap = val.as_dict()
            parts = [f"{f.name}={fmap[f.name].format_token()}" for f in np_spec.fields]
            tokens.append("{" + ",".join(parts) + "}")
    return f"{type_spec.name}<{','.join(tokens)}>"


def resolve_port_type(
    port: PortSpec,
    resolved_nttp: Mapping[str, StructuralValue],
    types_by_name: Mapping[str, TypeSpec],
) -> ValueType:
    """Substitute ``resolved_nttp`` into a non-param port's ``type`` and ``type_args``."""
    type_spec = types_by_name[port.type]
    if not type_spec.nttp_params:
        return ValueType.plain(type_spec.name)
    bound_args: dict[str, Any] = {}
    for param_decl, port_arg in zip(type_spec.nttp_params, port.type_args, strict=True):
        if isinstance(port_arg, TypeArgParam):
            bound_args[param_decl.name] = resolved_nttp[port_arg.value]
        else:
            bound_args[param_decl.name] = port_arg.value
    return build_value_type(
        type_spec, bound_args, context=f"port {port.name!r} ({type_spec.name!r})"
    )


def resolve_port_shape(
    port: PortSpec,
    resolved_nttp: Mapping[str, StructuralValue],
) -> tuple[int, ...] | None:
    """Substitute ``resolved_nttp`` into a tensor port's ``dims``, returning concrete shape."""
    if not port.is_tensor or port.dims is None or port.shape_fn is not None:
        return None
    out: list[int] = []
    for d in port.dims:
        if d is None:
            continue
        if isinstance(d, str):
            sv = resolved_nttp[d]
            if not isinstance(sv, StructuralScalar) or sv.kind not in ("u64", "i64"):
                raise ValueError(
                    f"port {port.name!r} symbolic dim {d!r} resolved to non-integer {sv!r}"
                )
            ival = sv.value
            if isinstance(ival, bool) or not isinstance(ival, int) or ival < 1:
                raise ValueError(
                    f"port {port.name!r} symbolic dim {d!r} resolved to invalid dimension {ival!r}"
                )
            out.append(ival)
        else:
            out.append(d)
    return tuple(out) if len(out) == len(port.dims) else None


def check_output_shape(
    shape: tuple[int, ...], dims: tuple[int | str | None, ...], context: str
) -> None:
    if len(shape) != len(dims):
        raise ValueError(f"{context} must have rank {len(dims)}, got {shape!r}")
    for axis, dim in enumerate(dims):
        if isinstance(dim, int) and shape[axis] != dim:
            raise ValueError(f"{context} requires size {dim} on axis {axis}, got {shape!r}")


def recorded_output_shapes(
    node: NodeSpec, shapes: tuple[tuple[str, tuple[int, ...]], ...]
) -> dict[str, tuple[int, ...]]:
    """Match saved dimensions to the outputs that need a Python shape function."""
    recorded = dict(shapes)
    required = {
        p.name: p for m in node.methods for p in m.ports if p.shape_fn is not None
    }
    for name in recorded.keys() - required.keys():
        raise ValueError(f"node {node.name!r}: unexpected recorded shape for port {name!r}")
    for name, port in required.items():
        if name not in recorded:
            raise ValueError(f"node {node.name!r}: missing recorded shape for output {name!r}")
        assert port.dims is not None
        check_output_shape(
            recorded[name], port.dims, f"node {node.name!r}: recorded shape for output {name!r}"
        )
    return recorded


@dataclass(frozen=True, slots=True)
class ResolvedFamilyCall:
    """Resolved template arguments and concrete port ``ValueType``s / shapes for one node call."""

    nttp_args: dict[str, StructuralValue]
    port_types: dict[str, ValueType]
    port_shapes: dict[str, tuple[int, ...] | None]


def resolve_node_family(
    node_spec: NodeSpec,
    explicit_nttp_args: Mapping[str, Any],
    input_types: Mapping[str, ValueType],
    input_shapes: Mapping[str, tuple[int, ...] | None],
    types_by_name: Mapping[str, TypeSpec],
    *,
    aggregate_input_types: Mapping[str, Sequence[ValueType]] = {},
    aggregate_input_shapes: Mapping[str, Sequence[tuple[int, ...]]] = {},
) -> ResolvedFamilyCall:
    """Resolve explicit + inferred NTTP arguments and substitute dependent port types/shapes.

    Single authoritative family resolver shared by generated Python factories and graph prep.
    Unifies all occurrences of inferred parameters across scalar, event, tensor, and aggregate
    input ports, rejecting conflicting, missing, unexpected, or mistyped bindings.
    """
    all_params = node_spec.nttp_param_map()
    explicit_specs = {p.name: p for p in node_spec.explicit_nttp_params()}
    inferred_specs = {p.name: p for p in node_spec.inferred_nttp_params()}

    # 1. Validate explicit NTTP arguments.
    inferred_passed = sorted(set(explicit_nttp_args) & set(inferred_specs))
    if inferred_passed:
        raise ValueError(
            f"node {node_spec.name!r} template parameter(s) {inferred_passed} are inferred from "
            f"inputs and must not be passed explicitly"
        )
    missing_explicit = [name for name in explicit_specs if name not in explicit_nttp_args]
    if missing_explicit:
        raise ValueError(
            f"node {node_spec.name!r} missing required NTTP argument(s): {missing_explicit}"
        )
    extra = sorted(set(explicit_nttp_args) - set(all_params))
    if extra:
        raise ValueError(
            f"node {node_spec.name!r} received unexpected NTTP argument(s): {extra}"
        )

    bound: dict[str, StructuralValue] = {}
    for name, np_spec in explicit_specs.items():
        bound[name] = coerce_structural_value(
            np_spec,
            explicit_nttp_args[name],
            context=f"node {node_spec.name!r} NTTP parameter {name!r}",
        )

    def _bind_param(param_name: str, raw_val: Any, *, source_desc: str) -> None:
        np_spec = all_params[param_name]
        norm = coerce_structural_value(
            np_spec,
            raw_val,
            context=(
                f"node {node_spec.name!r} inferred NTTP parameter "
                f"{param_name!r} ({source_desc})"
            ),
        )
        if param_name in bound:
            if bound[param_name] != norm:
                raise ValueError(
                    f"node {node_spec.name!r} conflicting bindings for template parameter "
                    f"{param_name!r}: {bound[param_name]!r} vs {norm!r} ({source_desc})"
                )
        else:
            bound[param_name] = norm

    def _unify_port_type(pname: str, port: PortSpec, actual_vt: ValueType, *, desc: str) -> None:
        validated_vt = validate_value_type(
            actual_vt,
            types_by_name,
            context=f"node {node_spec.name!r} {desc}",
        )
        if validated_vt.family != port.type:
            raise ValueError(
                f"node {node_spec.name!r} {desc} expects type {port.type!r}, "
                f"got {validated_vt.format_display()!r}"
            )
        target_spec = types_by_name[port.type]
        if not target_spec.nttp_params:
            return
        actual_args = validated_vt.arg_map()
        for idx, (param_decl, port_arg) in enumerate(
            zip(target_spec.nttp_params, port.type_args, strict=True)
        ):
            actual_val = actual_args[param_decl.name]
            if isinstance(port_arg, TypeArgParam):
                _bind_param(
                    port_arg.value,
                    actual_val,
                    source_desc=f"{desc} type_args[{idx}] ({param_decl.name})",
                )
            else:
                expected_lit = coerce_structural_value(
                    param_decl,
                    port_arg.value,
                    context=f"node {node_spec.name!r} {desc} type_args[{idx}]",
                )
                if actual_val != expected_lit:
                    raise ValueError(
                        f"node {node_spec.name!r} {desc} type_args[{idx}] ({param_decl.name}) "
                        f"expects {expected_lit!r}, got {actual_val!r} in "
                        f"{validated_vt.format_display()!r}"
                    )

    def _unify_port_shape(
        pname: str, port: PortSpec, actual_shape: tuple[int, ...] | None, *, desc: str
    ) -> None:
        if not port.is_tensor:
            return
        if actual_shape is None:
            if port.ndim is not None or port.dims is not None:
                raise ValueError(
                    f"node {node_spec.name!r} tensor {desc} requires a tensor input"
                )
            return
        if port.ndim is not None and len(actual_shape) != port.ndim:
            raise ValueError(
                f"node {node_spec.name!r} tensor {desc} expects rank {port.ndim}, "
                f"got shape {actual_shape!r}"
            )
        if port.dims is None:
            return
        if len(actual_shape) != len(port.dims):
            raise ValueError(
                f"node {node_spec.name!r} tensor {desc} expects rank "
                f"{len(port.dims)} (dims={port.dims!r}), got shape {actual_shape!r}"
            )
        for axis, (actual_dim, dim_spec) in enumerate(zip(actual_shape, port.dims, strict=True)):
            if isinstance(dim_spec, str):
                _bind_param(dim_spec, actual_dim, source_desc=f"{desc} dims[{axis}]")
            elif dim_spec is not None and actual_dim != dim_spec:
                raise ValueError(
                    f"node {node_spec.name!r} tensor {desc} expects dim[{axis}] == "
                    f"{dim_spec} (dims={port.dims!r}), got shape {actual_shape!r}"
                )

    # 2. Collect read ports and all ports, then unify every input occurrence.
    read_ports: dict[str, PortSpec] = {}
    all_ports: dict[str, PortSpec] = {}
    for method in node_spec.methods:
        for port in method.ports:
            if port.is_param:
                continue
            all_ports.setdefault(port.name, port)
            if port.access == "read":
                read_ports.setdefault(port.name, port)

    for pname, port in read_ports.items():
        if pname in input_types:
            _unify_port_type(pname, port, input_types[pname], desc=f"port {pname!r}")
        if pname in aggregate_input_types:
            members = aggregate_input_types[pname]
            if isinstance(port.length, str):
                _bind_param(port.length, len(members), source_desc=f"port {pname!r} length")
            elif port.length is not None and len(members) != port.length:
                raise ValueError(
                    f"node {node_spec.name!r} port {pname!r} expects length {port.length}, "
                    f"got {len(members)}"
                )
            for idx, member_vt in enumerate(members):
                _unify_port_type(pname, port, member_vt, desc=f"port {pname}[{idx}]")
        if pname in input_shapes:
            _unify_port_shape(pname, port, input_shapes[pname], desc=f"port {pname!r}")
        if pname in aggregate_input_shapes:
            for idx, member_shape in enumerate(aggregate_input_shapes[pname]):
                _unify_port_shape(pname, port, member_shape, desc=f"port {pname!r}[{idx}]")

    # 3. Verify every declared NTTP parameter is bound.
    unbound = [p.name for p in node_spec.nttp_params if p.name not in bound]
    if unbound:
        raise ValueError(
            f"node {node_spec.name!r} unbound template parameter(s): {unbound}"
        )

    ordered_nttp = {p.name: bound[p.name] for p in node_spec.nttp_params}

    # 4. Substitute resolved parameters into every port's concrete ValueType and shape.
    port_types: dict[str, ValueType] = {}
    port_shapes: dict[str, tuple[int, ...] | None] = {}
    for pname, port in all_ports.items():
        port_types[pname] = resolve_port_type(port, ordered_nttp, types_by_name)
        port_shapes[pname] = resolve_port_shape(port, ordered_nttp)

    return ResolvedFamilyCall(
        nttp_args=ordered_nttp,
        port_types=port_types,
        port_shapes=port_shapes,
    )
