"""End-to-end lowering from Tapeout ``Graph`` / ``GraphSnapshot`` to ``BoardSpec`` and C++20."""

from __future__ import annotations

from collections.abc import Collection
from itertools import chain

from tapeout.compile.schedule import ScheduledCopy, lower_schedule
from tapeout.emit import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Fused,
    Instance,
    Method,
    Ref,
    emit_board,
)
from tapeout.emit.bindings import check_board
from tapeout.emit.interpret import emit_plan
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    DimIndex,
    EventTensorSpec,
    FieldAccess,
    GatherSource,
    NodeCall,
    TensorGather,
    TensorIndex,
    TensorReshape,
    TensorSpec,
    TensorTranspose,
)
from tapeout.ir.refs import Endpoint, EventRef, ExternalRef, OutputRef, data_of
from tapeout.ir.tensor_view import TensorView, tensor_view
from tapeout.prep import (
    GraphSnapshot,
    NodeRegistry,
    ValidatedGraph,
    index_registry,
    prepare_graph,
)
from tapeout.prep.access_table import CallId
from tapeout.registry import RegistrySpec, ValueType
from tapeout.sort import CutConfig, NodeId, SchedulerFactory


def _view_name(view: TensorView) -> str:
    source = view.source
    name = (
        source.name if isinstance(source, ExternalRef) else f"node {source.node_id}.{source.port}"
    )
    for transform in reversed(view.transforms):
        if isinstance(transform, TensorTranspose):
            name += ".T"
        elif isinstance(transform, TensorReshape):
            name += f".reshape({', '.join(map(str, transform.shape))})"
        else:
            parts = []
            for dim, size in zip(transform.dims, transform.source.shape, strict=True):
                if isinstance(dim, DimIndex):
                    parts.append(str(dim.index))
                else:
                    stop = "" if dim.stop == size else str(dim.stop)
                    step = "" if dim.step == 1 else f":{dim.step}"
                    parts.append(f"{dim.start or ''}:{stop}{step}")
            name += f"[{', '.join(parts)}]"
    return name


def _resolve_ref(
    validated: ValidatedGraph, ep: GatherSource, views: dict[Endpoint, TensorView], port: str,
    *, strided: bool = False,
) -> Ref:
    """Resolve a gather source or data endpoint to an emit ``Ref``."""
    nodes = validated.snapshot.nodes
    if isinstance(ep, ExternalRef):
        return Ref(ep)
    if isinstance(ep, OutputRef):
        node = nodes[ep.node_id]
        if isinstance(node, FieldAccess):
            res = validated.field_resolutions[ep.node_id]
            base_ref = _resolve_ref(validated, res.base, views, port)
            return Ref(base_ref.base, base_ref.index, base_ref.fields + res.field_path)
        if isinstance(node, NodeCall):
            return Ref(ep)
        if isinstance(node, TensorGather):
            return Ref(BufferRef(ep.node_id))
        base = node.source.ref if isinstance(node, TensorIndex) else ep
    else:
        node = ep
        base = ep.source.ref
    view = views.get(base)
    if view is None:
        views[base] = view = tensor_view(nodes, base)
    root: Endpoint | BufferRef = view.source
    if isinstance(root, OutputRef) and isinstance(nodes[root.node_id], TensorGather):
        root = BufferRef(root.node_id)
    if isinstance(node, TensorIndex):
        return Ref(root, view.source_index(node))

    shape = node.shape if isinstance(node, TensorReshape) else node.output_shape
    offset = view.contiguous_offset()
    if offset is None:
        if strided and (layout := view.strides(shape)) is not None:
            return Ref(root, layout[0], shape=shape, strides=layout[1])
        raise ValueError(
            f"{port}: non-contiguous tensor view {_view_name(view)}; "
            "use a node that reorders the data or gather the elements"
        )
    return Ref(root, offset, shape=shape)


def _build_instance(
    validated: ValidatedGraph, nid: int, views: dict[Endpoint, TensorView]
) -> Instance:
    node = validated.snapshot.nodes[nid]
    assert isinstance(node, NodeCall)
    reads: dict[str, Ref | tuple[Ref, ...]] = {}
    for port_name, members in node.aggregate_inputs:
        reads[port_name] = tuple(
            _resolve_ref(validated, link, views, port_name) for link in members
        )
    for port_name, tensors in node.aggregate_tensor_inputs:
        reads[port_name] = tuple(
            _resolve_ref(validated, tensor.ref, views, f"{node.definition}.{port_name}[{j}]")
            for j, tensor in enumerate(tensors)
        )
    for port_name, link in node.inputs:
        reads[port_name] = _resolve_ref(validated, link, views, port_name)
    for port_name, ev_link in node.events:
        reads[port_name] = _resolve_ref(validated, ev_link.data, views, port_name)
    for port_name, payload in chain[tuple[str, TensorSpec | EventTensorSpec]](
        node.tensor_inputs, node.tensor_events,
    ):
        ref = _resolve_ref(
            validated, data_of(payload.ref), views, f"{node.definition}.{port_name}",
            strided=node.map_shape is not None,
        )
        shape = payload.shape
        if node.map_shape is not None and shape != node.map_shape:
            steps = ref.strides or ((1,) if len(shape) == 1 else (1, int(shape[0])))
            strides = tuple(0 if n == 1 else s for n, s in zip(shape, steps, strict=True))
            ref = Ref(ref.base, ref.index or 0, shape=node.map_shape, strides=strides)
        reads[port_name] = ref
    resolved = dict(validated.resolved_nttp_args.get(nid, {}))
    if node.map_shape is None:
        return Instance(node.definition, reads, resolved, node.output_shapes)
    ports = validated.node_defs[nid].all_read_ports()
    return Instance(
        node.definition, reads, resolved, node.output_shapes,
        map_shape=node.map_shape,
        mapped_ports=frozenset(name for name, port in ports.items() if port.is_tensor),
    )


def _assemble_board(
    graph: Graph | GraphSnapshot,
    registry: RegistrySpec | NodeRegistry,
    *,
    extra_roots: Collection[int],
    scheduler: SchedulerFactory | None,
    cut_config: CutConfig | None,
    require_contracts: bool,
    groups_cold: bool,
) -> tuple[RegistrySpec, BoardSpec]:
    node_reg = registry if isinstance(registry, NodeRegistry) else index_registry(registry)
    prepared = prepare_graph(
        graph, node_reg, extra_roots=extra_roots, require_contracts=require_contracts
    )
    sched = lower_schedule(
        prepared, scheduler=scheduler, cut_config=cut_config, groups_cold=groups_cold
    )
    validated = prepared.validated
    snapshot = validated.snapshot

    externals: dict[str, ValueType | Buffer] = {}
    for ext in snapshot.externals:
        ext_vt = validated.external_types[ext.name]
        if ext.shape is None:
            externals[ext.name] = ext_vt
        else:
            externals[ext.name] = Buffer(ext_vt, ext.shape)

    buffers: dict[BufferRef, Buffer] = {}
    for nid, node in snapshot.nodes.items():
        if isinstance(node, TensorGather):
            buf_vt = validated.node_output_types[(nid, "value")].value_type
            buffers[BufferRef(nid)] = Buffer(buf_vt, node.shape)

    in_place: dict[OutputRef, Ref] = {}
    for ep, nesting in sched.gather_plan.nesting_allocations.items():
        if not isinstance(ep, OutputRef):
            raise ValueError(f"cannot place non-output endpoint {ep} in_place")
        in_place[ep] = Ref(BufferRef(nesting.buffer_id), nesting.element_index)

    views: dict[Endpoint, TensorView] = {}
    instances = {nid: _build_instance(validated, nid, views) for nid in sched.instance_order}

    def method(cid: CallId) -> Method:
        ma = prepared.access_table[cid]
        assert ma.graph_node_id is not None
        return Method(ma.graph_node_id, ma.method_name)

    calls: dict[NodeId, Method | Fused | Copy | None] = {}
    for call_nid, binding in sched.call_bindings.items():
        if binding is None:
            calls[call_nid] = None
        elif isinstance(binding, ScheduledCopy):
            src_ref = _resolve_ref(validated, binding.copy.source, views, "gather")
            dst_ref = Ref(BufferRef(binding.copy.dest_buffer_id), binding.copy.dest_index)
            calls[call_nid] = Copy(
                src_ref, dst_ref, count=binding.count,
                source_stride=binding.source_stride, target_stride=binding.target_stride,
            )
        elif isinstance(binding, tuple):
            calls[call_nid] = Fused(tuple(map(method, binding)))
        else:
            calls[call_nid] = method(binding)

    outputs: dict[str, Ref] = {}
    output_events: dict[str, Endpoint] = {}
    for out_decl in snapshot.outputs:
        outputs[out_decl.name] = _resolve_ref(
            validated, data_of(out_decl.ref), views, f"output {out_decl.name!r}"
        )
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
    return node_reg.spec, spec


def lower_board(
    graph: Graph | GraphSnapshot,
    registry: RegistrySpec | NodeRegistry,
    *,
    extra_roots: Collection[int] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
    require_contracts: bool = False,
    groups_cold: bool = False,
) -> BoardSpec:
    """Lower a graph into a ``BoardSpec`` and validate its physical bindings and schedule."""
    reg_spec, spec = _assemble_board(
        graph,
        registry,
        extra_roots=extra_roots,
        scheduler=scheduler,
        cut_config=cut_config,
        require_contracts=require_contracts,
        groups_cold=groups_cold,
    )
    check_board(reg_spec, spec)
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
    groups_cold: bool = False,
) -> dict[str, str]:
    """Compile a ``Graph`` or ``GraphSnapshot`` end-to-end into a C++20 board source bundle."""
    reg_spec, spec = _assemble_board(
        graph,
        registry,
        extra_roots=extra_roots,
        scheduler=scheduler,
        cut_config=cut_config,
        require_contracts=require_contracts,
        groups_cold=groups_cold,
    )
    return emit_board(
        reg_spec,
        spec,
        name=name,
        reuse=reuse,
        chunks_per_tu=chunks_per_tu,
        shared=shared,
    )


def plan_board(
    graph: Graph | GraphSnapshot,
    registry: RegistrySpec | NodeRegistry,
    *,
    name: str = "board",
    extra_roots: Collection[int] = (),
    scheduler: SchedulerFactory | None = None,
    cut_config: CutConfig | None = None,
    require_contracts: bool = False,
) -> str:
    """Return a JSON plan for Board::interpret."""
    reg_spec, spec = _assemble_board(
        graph,
        registry,
        extra_roots=extra_roots,
        scheduler=scheduler,
        cut_config=cut_config,
        require_contracts=require_contracts,
        groups_cold=True,
    )
    return emit_plan(reg_spec, spec, name=name)


__all__ = ["compile_board", "lower_board", "plan_board"]
