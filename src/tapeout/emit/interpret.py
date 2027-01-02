"""Render the slow-group program as a plan for a prebuilt node library."""

import json
from collections.abc import Mapping, Sequence
from itertools import chain

from tapeout.emit.bindings import (
    BoardSpec,
    Construct,
    Ref,
    check_board,
    cleared_flags,
    flag_indices,
)
from tapeout.emit.program import Arg, ListArg, Program, lower_program
from tapeout.emit.storage import plan_storage
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import (
    NodeSpec,
    NttpParamSpec,
    PortSpec,
    RegistrySpec,
    StructuralValue,
    ValueType,
    extract_node_contract,
    extract_type_contract,
    format_abi_type,
)
from tapeout.registry.contracts import _transitive_type_contracts


def _arguments(
    params: Sequence[NttpParamSpec], values: Mapping[str, StructuralValue],
) -> list[tuple[str, object]]:
    return [(p.name, values[p.name].to_wire()) for p in params]


def _declaration(node: NodeSpec) -> dict[str, object]:
    """Use the registry's spelling and explicit defaults for a family contract."""
    record = extract_node_contract(node).model_dump(mode="json", exclude_defaults=True)
    record["has_state"] = node.has_state
    for method, spec in zip(record["methods"], node.methods, strict=True):
        method["static"] = method.pop("is_static", True)
        for port, original in zip(method.setdefault("ports", []), spec.ports, strict=True):
            if original.is_aggregate:
                port["length"] = original.length
            if original.type_args:
                port["type_args"] = [arg.model_dump(mode="json") for arg in original.type_args]
    return record


def emit_plan(registry: RegistrySpec, spec: BoardSpec, *, name: str) -> str:
    bound = check_board(registry, spec)
    families = registry.type_map()
    types = dict.fromkeys(chain(bound.types.values(), bound.port_types.values()))
    for root in dict.fromkeys(vt.family for vt in types):
        for field in _transitive_type_contracts(root, families)[1:]:
            types[ValueType.plain(field.name)] = None
    type_ids = {vt: i for i, vt in enumerate(types)}
    order = sorted(spec.entries, key=lambda name: name == "all")
    flags = flag_indices(spec, bound, order, True)
    clears = {
        i: cleared_flags(spec, bound, flags, entry)
        for i, entry in enumerate(spec.entries.values())
    }
    layout = plan_storage(
        [entry.plan for entry in spec.entries.values()], bound.access, bound.candidates,
        force_slots=frozenset(clears),
    )
    program = lower_program(spec, bound, layout, flags, {}, clears)
    init = lower_program(spec, bound, layout, flags, {}, {}, construction=True)
    slots = {root: i for i, root in enumerate(r for r in bound.types if r not in spec.in_place)}
    immutable: set[OutputRef] = set()

    def address(ref: Ref, slot: int | None = None) -> object:
        ref = bound.resolve(ref)
        index = slots[ref.base] if slot is None else len(slots) + slot
        if ref.index is not None or ref.fields:
            return index, ref.index, ref.shape, ref.fields
        return index

    def argument(arg: Arg | ListArg, shape: tuple[int, ...] | None) -> object:
        if isinstance(arg, ListArg):
            members = spec.instances[arg.instance].reads[arg.port]
            assert isinstance(members, tuple)
            return [address(ref) for ref in members]
        ref = arg.ref
        if arg.slot is not None and ref.index is None and arg.dims:
            # Equal-size tensors of different shapes can use the same scratch slot.
            ref = Ref(ref.base, 0, shape=shape or arg.dims)
        at = address(ref, arg.slot)
        if shape and arg.dims:
            return at, arg.flag_or_count, arg.dims
        return at if isinstance(at, int) and not arg.flag_or_count else (at, arg.flag_or_count)

    def initializer(i: int, port: PortSpec) -> object:
        if port.is_param:
            return None
        if port.access == "write":
            root = OutputRef(i, port.name)
            if port.immutable:
                immutable.add(root)
                return slots[root]
            ref = bound.resolve(Ref(root))
            flag = flags[root] if port.is_event else 0
        else:
            source = spec.instances[i].reads[port.name]
            if isinstance(source, tuple):
                return [address(ref) for ref in source]
            ref = bound.resolve(source)
            flag = 0
        shape = spec.instances[i].map_shape
        dims = (ref.strides or (1, shape[0])) if port.is_tensor and shape else ()
        return argument(Arg(ref, ref, flag, dims), shape)

    declarations: dict[str, object] = {}
    definitions: list[dict[str, object]] = []
    definition_ids: dict[tuple[str, tuple[tuple[str, StructuralValue], ...]], int] = {}
    nodes = []
    node_ids = {i: index for index, i in enumerate(spec.instances)}
    originals = {node.name: node for node in registry.nodes}
    for i, node in bound.nodes.items():
        args = bound.resolved_nttp_args[i]
        definition = node.name, tuple(args.items())
        if definition not in definition_ids:
            definition_ids[definition] = len(definitions)
            if node.name not in declarations:
                # The library reports the scalar signature before mapping.
                declarations[node.name] = _declaration(originals[node.name])
            definitions.append({
                "name": node.name, "cpp_type": node.cpp_type,
                "args": _arguments(node.nttp_params, args),
            })
        ports = next((m.ports for m in node.methods if m.kind == "init"), ())
        nodes.append((i, definition_ids[definition], [initializer(i, p) for p in ports],
                      spec.instances[i].map_shape))

    def tables(code: Program) -> dict[str, object]:
        return {
            "calls": [
                (node_ids[c.instance], c.method, [argument(a, c.shape) for a in c.args],
                 c.shape, c.members)
                for c in code.calls
            ],
            "copies": [
                (address(op.source.ref, op.source.slot), address(op.target.ref, op.target.slot),
                 op.count, op.source_stride, op.target_stride)
                for op in code.copies
            ],
        }

    outputs = []
    for key, ref in spec.outputs.items():
        trigger = spec.output_events.get(key)
        outputs.append({
            "name": key, "at": address(ref),
            "event": flags[trigger] if trigger is not None else None,
        })
    inputs = [
        {"name": key, "value": slots[ExternalRef(key)], "flag": flags[ExternalRef(key)]}
        for key in spec.externals
    ]
    return json.dumps({
        "version": 1, "name": name, "flags": len(flags),
        "declarations": declarations, "definitions": definitions,
        "types": [
            {
                "definition": {
                    **extract_type_contract(families[vt.family]).model_dump(
                        mode="json", exclude_defaults=True,
                        exclude={"nttp_params": {"__all__": {"source"}}},
                    ),
                    "copy_assignable": families[vt.family].copy_assignable,
                },
                "abi": format_abi_type(vt, families[vt.family]),
                "args": _arguments(families[vt.family].nttp_params, vt.arg_map()),
            }
            for vt in types
        ],
        "values": [
            (type_ids[bound.types[root]], root in immutable, root in layout.off_board,
             None if root in bound.loop_locals else bound.shape_of(Ref(root)))
            for root in slots
        ],
        "scratch": [slots[program.scratch[i]] for i in range(len(program.scratch))],
        "nodes": nodes, "inputs": inputs, "outputs": outputs,
        "init": {
            **tables(init),
            "steps": [
                ("construct", node_ids[s.instance]) if isinstance(s, Construct)
                else s.index if s.kind == "call" else (s.kind, s.index)
                for s in init.init
            ],
        },
        **tables(program),
        "steps": [s.index if s.kind == "call" else (s.kind, s.index, s.end) for s in program.steps],
        "clears": program.clears,
        "groups": [(key, *program.groups[i]) for i, key in enumerate(spec.entries)],
        "unique_names": sorted(spec.unique_names.items()), "dead_params": sorted(spec.dead_params),
    }, allow_nan=False, separators=(",", ":"))
