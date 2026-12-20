"""End-to-end lowering from Tapeout ``Graph`` / ``GraphSnapshot`` to ``BoardSpec`` and C++20."""

from __future__ import annotations

import math
from collections.abc import Collection

from tapeout.compile.schedule import ScheduledCopy, lower_schedule
from tapeout.emit import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Instance,
    Method,
    Ref,
    emit_board,
)
from tapeout.emit.bindings import check_board
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    FieldAccess,
    NodeCall,
    StructuralConstant,
    TensorGather,
    TensorIndex,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, Link, OutputRef, data_of
from tapeout.prep import (
    GraphSnapshot,
    NodeRegistry,
    ValidatedGraph,
    index_registry,
    prepare_graph,
)
from tapeout.prep._ir_walk import column_major_index
from tapeout.registry import RegistrySpec, ValueType
from tapeout.sort import CutConfig, NodeId, SchedulerFactory


def _resolve_ref(validated: ValidatedGraph, link: Link) -> Ref:
    """Resolve a ``Link`` through ``FieldAccess`` and ``TensorIndex`` to an emit ``Ref``."""
    ep = data_of(link)
    if isinstance(ep, ExternalRef):
        return Ref(ep)

    nodes = validated.snapshot.nodes
    node = nodes[ep.node_id]
    if isinstance(node, FieldAccess):
        res = validated.field_resolutions[ep.node_id]
        base_ref = _resolve_ref(validated, res.base)
        return Ref(base_ref.base, base_ref.index, base_ref.fields + res.field_path)

    if isinstance(node, TensorIndex):
        flat = column_major_index(node.indices, node.source.shape)
        src_ep = data_of(node.source.ref)
        if isinstance(src_ep, ExternalRef):
            return Ref(src_ep, flat)
        src_node = nodes[src_ep.node_id]
        if isinstance(src_node, TensorGather):
            return Ref(BufferRef(src_ep.node_id), flat)
        raise ValueError(
            f"unsupported native TensorIndex source node {src_ep.node_id}: "
            f"{type(src_node).__name__}"
        )

    if isinstance(node, TensorGather):
        return Ref(BufferRef(ep.node_id))

    if isinstance(node, (NodeCall, StructuralConstant)):
        return Ref(ep)

    raise ValueError(f"unsupported native view node {ep.node_id}: {type(node).__name__}")


def _build_instance(validated: ValidatedGraph, nid: int) -> Instance | StructuralConstant:
    node = validated.snapshot.nodes[nid]
    if isinstance(node, StructuralConstant):
        return node
    assert isinstance(node, NodeCall)
    if (
        node.tensor_inputs
        or node.aggregate_inputs
        or node.aggregate_tensor_inputs
        or node.tensor_events
    ):
        raise ValueError(
            f"node {nid} ({node.definition!r}) uses tensor or aggregate ports "
            f"not yet supported by native board emission"
        )
    reads: dict[str, Ref] = {}
    for port_name, link in node.inputs:
        reads[port_name] = _resolve_ref(validated, link)
    for port_name, ev_link in node.events:
        reads[port_name] = _resolve_ref(validated, ev_link)
    resolved = dict(validated.resolved_nttp_args.get(nid, {}))
    return Instance(node.definition, reads, resolved)


def lower_board(
    graph: Graph | GraphSnapshot,
    registry: RegistrySpec | NodeRegistry,
    *,
    extra_roots: Collection[int] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
    require_contracts: bool = False,
) -> BoardSpec:
    """Lower a ``Graph`` or ``GraphSnapshot`` into a validated ``BoardSpec``.

    Runs ``prepare_graph`` -> ``plan_graph_gathers`` -> ``lower_schedule`` -> ``BoardSpec``
    and verifies physical/type/construction/schedule invariants with ``check_board``.
    """
    node_reg = registry if isinstance(registry, NodeRegistry) else index_registry(registry)
    prepared = prepare_graph(
        graph, node_reg, extra_roots=extra_roots, require_contracts=require_contracts
    )
    sched = lower_schedule(prepared, scheduler=scheduler, cut_config=cut_config)
    validated = prepared.validated
    snapshot = validated.snapshot

    externals: dict[str, ValueType | Buffer] = {}
    for ext in snapshot.externals:
        ext_vt = validated.external_types[ext.name]
        if ext.shape is None:
            externals[ext.name] = ext_vt
        else:
            externals[ext.name] = Buffer(ext_vt, math.prod(ext.shape))

    buffers: dict[BufferRef, Buffer] = {}
    for nid, node in snapshot.nodes.items():
        if isinstance(node, TensorGather):
            buf_vt = validated.node_output_types[(nid, "value")].value_type
            buffers[BufferRef(nid)] = Buffer(buf_vt, len(node.sources))

    in_place: dict[OutputRef, Ref] = {}
    for ep, nesting in sched.gather_plan.nesting_allocations.items():
        if not isinstance(ep, OutputRef):
            raise ValueError(f"cannot place non-output endpoint {ep} in_place")
        in_place[ep] = Ref(BufferRef(nesting.buffer_id), nesting.element_index)

    instances = {nid: _build_instance(validated, nid) for nid in sched.instance_order}

    calls: dict[NodeId, Method | Copy | None] = {}
    for call_nid, binding in sched.call_bindings.items():
        if binding is None:
            calls[call_nid] = None
        elif isinstance(binding, ScheduledCopy):
            src_ref = _resolve_ref(validated, binding.copy.source)
            dst_ref = Ref(BufferRef(binding.copy.dest_buffer_id), binding.copy.dest_index)
            calls[call_nid] = Copy(src_ref, dst_ref)
        else:
            ma = prepared.access_table[binding]
            assert ma.graph_node_id is not None
            calls[call_nid] = Method(ma.graph_node_id, ma.method_name)

    outputs: dict[str, Ref] = {}
    output_events: dict[str, Endpoint] = {}
    for out_decl in snapshot.outputs:
        outputs[out_decl.name] = _resolve_ref(validated, out_decl.ref)
        if isinstance(out_decl.ref, EventRef):
            output_events[out_decl.name] = out_decl.ref.trigger

    unique_names = {
        name: nid
        for nid, names in snapshot.unique_names.items()
        if nid in snapshot.dead_params
        or (isinstance(node := snapshot.nodes[nid], NodeCall) and node.params is not None)
        for name in names
    }

    spec = BoardSpec(
        instances=instances,
        externals=externals,
        buffers=buffers,
        calls=calls,
        events=dict(sched.events),
        outputs=outputs,
        entries=dict(sched.entries),
        propagation=sched.propagation,
        in_place=in_place,
        output_events=output_events,
        init_copies=dict(sched.init_copies),
        dead_params=snapshot.dead_params,
        unique_names=unique_names,
    )
    check_board(node_reg.spec, spec)
    return spec


def compile_board(
    graph: Graph | GraphSnapshot,
    registry: RegistrySpec | NodeRegistry,
    *,
    name: str = "board",
    reuse: bool = True,
    chunks_per_tu: int = 16,
    shared: bool = True,
    extra_roots: Collection[int] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
    require_contracts: bool = False,
) -> dict[str, str]:
    """Compile a ``Graph`` or ``GraphSnapshot`` end-to-end into a C++20 board source bundle."""
    reg_spec = registry.spec if isinstance(registry, NodeRegistry) else registry
    spec = lower_board(
        graph,
        registry,
        extra_roots=extra_roots,
        scheduler=scheduler,
        cut_config=cut_config,
        require_contracts=require_contracts,
    )
    return emit_board(
        reg_spec,
        spec,
        name=name,
        reuse=reuse,
        chunks_per_tu=chunks_per_tu,
        shared=shared,
    )


__all__ = ["compile_board", "lower_board"]
