"""Bindings use plan call IDs, not construction positions or the payload's producer."""

from dataclasses import replace

import pytest

from tapeout.emit.bindings import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    check_board,
)
from tapeout.emit.storage import Access
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import (
    MethodSpec,
    NodeSpec,
    PortSpec,
    StructuralScalar,
    StructuralValue,
    ValueType,
    load_registry_schema,
)
from tapeout.sort.types import (
    CutContinuation,
    EventHandler,
    EventId,
    ExecutionFrame,
    ExecutionPlan,
    NodeId,
    NodeItem,
    PlainNode,
)
from tests.emit import REGISTRY_PATH, registry_with_constant_f64

REGISTRY = load_registry_schema(REGISTRY_PATH)
TICK, ALERT = EventId(1), EventId(2)
MARK, COMPUTE, JOIN, LOG = map(NodeId, (10, 11, 12, 13))
PULSE, LAST = OutputRef(0, "pulse"), OutputRef(1, "last")
TICKS, BOOKS = ExternalRef("tick"), ExternalRef("books")
POINT = OutputRef(0, "point")
POINTS, PRICES = BufferRef(0), BufferRef(9)
POINT_X = Ref(POINT, fields=("x",))
COPY = NodeId(30)
STRIDED = Copy(
    Ref(BOOKS, 1, ("ask", "price")), Ref(PRICES, 0), count=2, source_stride=2, target_stride=3
)

SEED = NodeSpec(
    name="Seed", cpp_type="Seed",
    methods=(MethodSpec(
        kind="init", name="init",
        ports=(
            PortSpec(name="seed", access="read", kind="scalar", type="F64"),
            PortSpec(name="out", access="write", kind="scalar", type="F64"),
        ),
    ),),
)
WITH_SEED = REGISTRY.model_copy(update={"nodes": (*REGISTRY.nodes, SEED)})


def _sequence(*calls: NodeId) -> ExecutionPlan:
    return ExecutionPlan(
        tuple(NodeItem(call) for call in calls), {call: PlainNode() for call in calls},
        {}, frozenset(),
    )


def _linked() -> BoardSpec:
    plan = ExecutionPlan(
        root=(
            ExecutionFrame(TICK, (NodeItem(MARK), NodeItem(COMPUTE))),
            NodeItem(JOIN), CutContinuation(), ExecutionFrame(ALERT, (NodeItem(LOG),)),
        ),
        node_types={
            MARK: EventHandler(TICK), COMPUTE: PlainNode((ALERT,)),
            JOIN: PlainNode((ALERT,)), LOG: EventHandler(ALERT),
        },
        events={ALERT: JOIN}, external_events=frozenset({TICK}),
    )
    price = Ref(BOOKS, 1, ("bid", "price"))
    return BoardSpec(
        instances={
            0: Instance("Pulse", {"input": price}),
            1: Instance("EventLogger", {"log": price}),
        },
        externals={"books": Buffer("BBO", 2), "tick": "Unit"}, buffers={},
        calls={MARK: None, COMPUTE: Method(0, "compute"), JOIN: None, LOG: Method(1, "on_log")},
        events={TICK: TICKS, ALERT: PULSE}, outputs={"price": Ref(LAST)},
        output_events={"price": PULSE},
        entries={"all": Entry(plan, ("books", "tick")), "ticks": Entry(plan, ("tick",))},
        propagation=plan,
    )


def _copy_board(copy: Copy = STRIDED) -> BoardSpec:
    plan = _sequence(COMPUTE, COPY)
    return BoardSpec(
        instances={0: Instance("PointProducer", {})},
        externals={"books": Buffer("BBO", 4)},
        buffers={POINTS: Buffer("Point2D", 2), PRICES: Buffer("F64", 4)},
        in_place={POINT: Ref(POINTS, 1)},
        calls={COMPUTE: Method(0, "compute"), COPY: copy}, events={},
        outputs={"prices": Ref(PRICES), "x": POINT_X},
        entries={"all": Entry(plan, ("books",))}, propagation=plan, init_copies={1: (COPY,)},
    )


def _structural(definition: str, value: StructuralValue, value_type: str = "F64") -> BoardSpec:
    literal = Ref(OutputRef(9, "output"))
    return BoardSpec(
        instances={9: Instance(definition, {}, {"value": value})},
        externals={}, buffers={PRICES: Buffer(value_type, 1)}, events={},
        outputs={"literal": literal, "gathered": Ref(PRICES)},
        calls={COPY: Copy(literal, Ref(PRICES, 0))}, init_copies={1: (COPY,)},
        entries={"all": Entry(_sequence(), ())}, propagation=_sequence(COPY),
    )


def test_unit_trigger_with_unrelated_projected_payload_and_scoped_clears() -> None:
    board = check_board(REGISTRY, _linked())
    assert {i: n.name for i, n in board.nodes.items()} == {0: "Pulse", 1: "EventLogger"}
    assert {i: m.name for i, m in board.methods.items()} == {COMPUTE: "compute", LOG: "on_log"}
    assert board.type_of(Ref(BOOKS, 1, ("bid", "price"))) == ValueType.plain("F64")
    assert board.types[PULSE] == ValueType.plain("Unit")
    assert board.access[COMPUTE] == Access((), (PULSE,), (ALERT,))
    assert board.access[JOIN] is None


def test_no_id_required_for_an_unguarded_event_output() -> None:
    spec, plan = _linked(), _sequence(COMPUTE)
    board = check_board(REGISTRY, replace(
        spec, entries={"all": Entry(plan, ("books", "tick"))},
        calls={COMPUTE: Method(0, "compute")}, events={}, propagation=plan,
    ))
    assert board.types[PULSE] == ValueType.plain("Unit")


@pytest.mark.parametrize(("spec", "error"), [
    (replace(_linked(), events={TICK: TICKS}), "missing event binding"),
    (replace(_linked(), events={TICK: TICKS, ALERT: LAST}), "invalid trigger"),
    (replace(_linked(), events={TICK: PULSE, ALERT: TICKS}), "external event"),
    (replace(_linked(), output_events={"price": LAST}), "invalid output event"),
    (replace(_linked(), output_events={"absent": TICKS}), "invalid output event"),
    (replace(_linked(), in_place={PULSE: Ref(TICKS)}), "event output"),
    (replace(_linked(), events={**_linked().events, EventId(99): PULSE}), "share a trigger"),
    (replace(_linked(), events={**_linked().events, EventId(99): TICKS}), "share a trigger"),
])
def test_event_and_flag_binding_invariants(spec: BoardSpec, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, spec)


def test_entry_clear_and_default_group_invariants() -> None:
    spec = _linked()
    for clears, error in [
        (("tick", "tick"), "invalid external clears.*ticks"),
        (("tick", "absent"), "invalid external clears.*ticks"),
        (("books",), "ticks.*clear external"),
    ]:
        group = replace(spec.entries["ticks"], clears=clears)
        with pytest.raises(ValueError, match=error):
            check_board(REGISTRY, replace(spec, entries={**spec.entries, "ticks": group}))
    copy_spec = _copy_board()
    with pytest.raises(ValueError, match="missing default entry"):
        check_board(REGISTRY, replace(copy_spec, entries={}))
    with pytest.raises(ValueError, match="default entry must clear"):
        check_board(REGISTRY, replace(copy_spec, entries={"all": Entry(copy_spec.propagation, ())}))


def test_event_producer_and_writer_invariants() -> None:
    spec = _linked()
    ticks = spec.entries["ticks"]
    no_writer = replace(
        ticks.plan, root=(NodeItem(JOIN), ExecutionFrame(ALERT, (NodeItem(LOG),))),
        node_types={JOIN: PlainNode((ALERT,)), LOG: EventHandler(ALERT)},
    )
    entries = {**spec.entries, "ticks": replace(ticks, plan=no_writer)}
    with pytest.raises(ValueError, match="ticks missing writer"):
        check_board(REGISTRY, replace(spec, entries=entries))

    other = NodeId(20)
    plan = ExecutionPlan(
        (NodeItem(COMPUTE), NodeItem(other), ExecutionFrame(ALERT, (NodeItem(LOG),))),
        {COMPUTE: PlainNode((ALERT,)), other: PlainNode(), LOG: EventHandler(ALERT)},
        {ALERT: COMPUTE}, frozenset(),
    )
    p2 = Instance("Pulse", {"input": Ref(BOOKS, 0, ("bid", "price"))})
    wrong_owner = replace(
        spec,
        instances={**spec.instances, 2: p2},
        calls={COMPUTE: Method(0, "compute"), other: Method(2, "compute"),
               LOG: Method(1, "on_log")},
        events={ALERT: OutputRef(2, "pulse")}, propagation=plan,
        entries={"all": Entry(plan, ("tick", "books"))},
    )
    with pytest.raises(ValueError, match="producer of event 2 does not write"):
        check_board(REGISTRY, wrong_owner)


@pytest.mark.parametrize(("reads", "error"), [
    ({}, "missing input"),
    ({"input": Ref(LAST), "typo": Ref(LAST)}, "unknown inputs"),
    ({"input": Ref(TICKS)}, "expects F64"),
])
def test_read_port_contract(reads: dict[str, Ref], error: str) -> None:
    spec = _linked()
    instances = {0: Instance("Pulse", reads), 1: spec.instances[1]}
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, replace(spec, instances=instances))


def test_propagation_cannot_omit_a_compute_binding() -> None:
    plan = _sequence(COPY)
    spec = replace(
        _copy_board(), calls={COPY: STRIDED}, propagation=plan,
        entries={"all": Entry(plan, ("books",))},
    )
    with pytest.raises(ValueError, match="missing compute binding"):
        check_board(REGISTRY, spec)


def test_matrix_list_rejects_vector_as_second_member() -> None:
    matrices = PortSpec(
        name="matrices", access="read", kind="aggregate_tensor", type="F64", dims=(2, None)
    )
    reader = NodeSpec(
        name="Reader", cpp_type="Reader", has_state=False,
        methods=(MethodSpec(kind="compute", name="compute", is_static=True, ports=(matrices,)),),
    )
    registry = REGISTRY.model_copy(update={"nodes": (reader,)})
    plan = _sequence(COMPUTE)
    members = (Ref(BOOKS), Ref(BOOKS, 2, shape=(2,)))
    spec = BoardSpec(
        instances={0: Instance("Reader", {"matrices": members})},
        externals={"books": Buffer("F64", (2, 3))}, buffers={}, events={}, outputs={},
        calls={COMPUTE: Method(0, "compute")}, propagation=plan,
        entries={"all": Entry(plan, ("books",))},
    )
    with pytest.raises(ValueError, match=r"matrices\[1\] expects a tensor of rank 2"):
        check_board(registry, spec)


def test_call_and_method_binding_invariants() -> None:
    spec = _linked()
    calls = dict(spec.calls)
    del calls[MARK]
    with pytest.raises(ValueError, match="missing call binding 10"):
        check_board(REGISTRY, replace(spec, calls=calls))
    for bad in (Method(1, "init"), Method(-1, "on_log"), Method(0, "other")):
        with pytest.raises(ValueError, match="runtime method"):
            check_board(REGISTRY, replace(spec, calls={**spec.calls, LOG: bad}))
    swapped = {**spec.calls, COMPUTE: None, MARK: Method(0, "compute")}
    with pytest.raises(ValueError, match="handler role"):
        check_board(REGISTRY, replace(spec, calls=swapped))
    copy_spec = _copy_board()
    with pytest.raises(ValueError, match="call 10 .*duplicate runtime method"):
        check_board(REGISTRY, replace(
            copy_spec, calls={**copy_spec.calls, MARK: Method(0, "compute")},
            propagation=_sequence(COMPUTE, MARK, COPY),
        ))


def test_in_place_projection_is_a_buffer_read_for_copies_and_consumers() -> None:
    spec = _copy_board(Copy(POINT_X, Ref(PRICES, 0)))
    plan = ExecutionPlan(
        (ExecutionFrame(TICK, (NodeItem(LOG),)),), {LOG: EventHandler(TICK)}, {}, frozenset({TICK}),
    )
    board = check_board(REGISTRY, replace(
        spec, instances={**spec.instances, 1: Instance("EventLogger", {"log": POINT_X})},
        calls={**spec.calls, LOG: Method(1, "on_log")}, events={TICK: BOOKS},
        entries={"all": Entry(plan, ("books",))},
        propagation=replace(
            plan, root=spec.propagation.root + plan.root,
            node_types={**spec.propagation.node_types, **plan.node_types},
        ),
    ))
    assert board.resolve(POINT_X) == Ref(POINTS, 1, ("x",))
    assert board.types[POINT] == ValueType.plain("Point2D")
    assert board.type_of(POINT_X) == ValueType.plain("F64")
    assert board.access[COMPUTE] == board.access[COPY] == Access()
    assert board.access[LOG] == Access((), (LAST,))


@pytest.mark.parametrize("source", [Ref(POINT), Ref(POINTS, 1)])
def test_copy_between_buffer_elements_depends_on_the_in_place_writer(source: Ref) -> None:
    spec = _copy_board(Copy(source, Ref(POINTS, 0)))
    board = check_board(REGISTRY, spec)
    assert board.resolve(source) == Ref(POINTS, 1) and board.access[COPY] == Access()
    with pytest.raises(ValueError, match="init copy .*before construction"):
        check_board(REGISTRY, replace(spec, init_copies={0: (COPY,)}))


@pytest.mark.parametrize(("copy", "error"), [
    (replace(STRIDED, source_stride=3), "out of bounds"),
    (replace(STRIDED, target_stride=4), "out of bounds"),
    (replace(STRIDED, count=0), "positive"),
    (Copy(Ref(POINT), Ref(PRICES, 0)), "type mismatch"),
    (Copy(Ref(POINT), Ref(POINTS, 1)), "distinct storage elements"),
    (Copy(Ref(PRICES, 0), Ref(PRICES, 2), count=2), "distinct storage roots"),
    (Copy(Ref(POINTS, 0), Ref(POINTS, 1)), "overlapping writes"),
    (Copy(POINT_X, Ref(BOOKS, 0)), "owned buffer"),
    (Copy(STRIDED.source, Ref(POINTS, 0, ("x",))), "whole owned buffer"),
    (Copy(POINT_X, Ref(PRICES, 0), count=2), "explicit element indices"),
])
def test_copy_checks_physical_locations(copy: Copy, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, _copy_board(copy))


def test_in_place_ownership_and_overlap_invariants() -> None:
    spec = _copy_board()
    for target in (Ref(BOOKS, 0), Ref(POINTS), Ref(POINT), Ref(PRICES, 0)):
        with pytest.raises(ValueError, match="whole owned buffer|type mismatch"):
            check_board(REGISTRY, replace(spec, in_place={POINT: target}))

    instances = {0: Instance("Interleaved", {"input": Ref(PRICES, 0)})}
    left, right = OutputRef(0, "negated"), OutputRef(0, "doubled")
    with pytest.raises(ValueError, match="whole owned buffer"):
        check_board(REGISTRY, replace(
            spec, instances=instances, in_place={left: Ref(POINTS, 0, ("x",))}, outputs={},
        ))
    two = replace(spec, instances=instances, outputs={"result": Ref(PRICES)})
    distinct = {left: Ref(PRICES, 1), right: Ref(PRICES, 2)}
    board = check_board(REGISTRY, replace(two, in_place=distinct))
    assert board.resolve(Ref(right)) == Ref(PRICES, 2)
    # STRIDED writes slots 0 and 3. Only the second write collides.
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, replace(two, in_place={**distinct, right: Ref(PRICES, 3)}))
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, replace(two, in_place={**distinct, right: Ref(PRICES, 1)}))


def test_init_copies_ordering_and_per_element_readiness() -> None:
    spec = _copy_board()
    final, save = BufferRef(11), NodeId(31)
    plan = _sequence(COMPUTE, COPY, save)
    chained = replace(
        spec, calls={**spec.calls, save: Copy(Ref(PRICES, 3), Ref(final, 0))},
        buffers={**spec.buffers, final: Buffer("F64", 1)},
        entries={"all": Entry(plan, ("books",))}, init_copies={1: (COPY, save)}, propagation=plan,
    )
    assert check_board(REGISTRY, chained).type_of(Ref(final, 0)) == ValueType.plain("F64")
    with pytest.raises(ValueError, match="init copy 31 .*before construction"):
        check_board(REGISTRY, replace(chained, init_copies={1: (save, COPY)}))

    strided = Copy(Ref(POINTS, 0, ("x",)), Ref(PRICES, 0), count=2)
    early = replace(
        _copy_board(strided), buffers={POINTS: Buffer("Point2D", 3), PRICES: Buffer("F64", 4)},
        init_copies={0: (COPY,)},
    )
    with pytest.raises(ValueError, match="init copy .*before construction"):
        check_board(REGISTRY, early)
    calls = {**early.calls, COPY: replace(strided, source_stride=2)}
    check_board(REGISTRY, replace(early, calls=calls))


def test_strides_and_init_readiness_invariants() -> None:
    spec = _copy_board()
    prices = Ref(PRICES, 1, shape=(2,), strides=(2,))
    seed = Instance("Seed", {"seed": prices})
    with pytest.raises(ValueError, match="only a mapped input can read with strides"):
        check_board(WITH_SEED, replace(spec, instances={**spec.instances, 9: seed}))
    with pytest.raises(ValueError, match="only a mapped input can read with strides"):
        check_board(REGISTRY, replace(spec, outputs={"prices": prices}))

    mapped = replace(seed, map_shape=(2,), mapped_ports=frozenset({"seed"}))
    with pytest.raises(ValueError, match="init of instance 9 .*before construction"):
        check_board(WITH_SEED, replace(spec, instances={9: mapped, **spec.instances}))
    bad = replace(mapped, reads={"seed": replace(prices, strides=(3,))})
    with pytest.raises(ValueError, match="slice out of bounds"):
        check_board(WITH_SEED, replace(spec, instances={9: bad, **spec.instances}))

    field_seed = Instance("Seed", {"seed": POINT_X})
    with pytest.raises(ValueError, match="init of instance 9 .*before construction"):
        check_board(WITH_SEED, replace(spec, instances={9: field_seed, **spec.instances}))
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(WITH_SEED, replace(spec, instances={**spec.instances, 9: field_seed}))


def test_strided_init_copies_propagate_readiness_per_element_through_a_second_copy() -> None:
    first = Copy(Ref(POINTS, 0, ("x",)), Ref(PRICES, 0), count=2, target_stride=3)
    spec = _copy_board(first)
    final, save = BufferRef(11), NodeId(31)
    plan = _sequence(COMPUTE, COPY, save)
    spec = replace(
        spec, instances={**spec.instances, 9: Instance("Seed", {"seed": Ref(final, 0)})},
        buffers={**spec.buffers, final: Buffer("F64", 1)},
        calls={**spec.calls, save: Copy(Ref(PRICES, 0), Ref(final, 0))},
        entries={"all": Entry(plan, ("books",))}, propagation=plan, init_copies={1: (COPY, save)},
    )
    assert check_board(WITH_SEED, spec).type_of(Ref(final, 0)) == ValueType.plain("F64")
    bad_calls = {**spec.calls, save: Copy(Ref(PRICES, 3), Ref(final, 0))}
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(WITH_SEED, replace(spec, calls=bad_calls))


def test_sparse_identical_instances_remain_distinct_when_only_one_escapes() -> None:
    high = 2**64 - 1
    left, right = OutputRef(high, "output"), OutputRef(2, "output")
    add = Instance("Add", {"a": Ref(OutputRef(9, "output")), "b": Ref(OutputRef(9, "output"))})
    plan = _sequence(COMPUTE, MARK, COPY)
    spec = BoardSpec(
        instances={9: Instance("Constant", {}), high: add, 2: add},
        externals={}, buffers={PRICES: Buffer("F64", 1)},
        calls={COMPUTE: Method(high, "compute"), MARK: Method(2, "compute"),
               COPY: Copy(Ref(right), Ref(PRICES, 0))},
        events={}, outputs={"sum": Ref(left), "gather": Ref(PRICES)},
        entries={"all": Entry(_sequence(), ())}, propagation=plan,
        dead_params=frozenset({0, 5, 20}),
        unique_names={"9": 2, "constant": 9, "also": 9, "removed": 20},
    )
    board = check_board(REGISTRY, spec)
    assert list(board.nodes) == [9, high, 2] and board.resolve(Ref(left)) == Ref(left)
    assert board.candidates == {right: ValueType.plain("F64")}
    assert board.access[COPY] == Access((right,))
    assert board.access[MARK] == Access((OutputRef(9, "output"),) * 2, (right,))


@pytest.mark.parametrize("missing", [COMPUTE, COPY])
def test_propagation_covers_every_compute_and_copy(missing: NodeId) -> None:
    spec = _copy_board()
    plan = replace(spec.propagation, root=(NodeItem(COPY if missing == COMPUTE else COMPUTE),))
    bad = replace(spec, propagation=plan, entries={"all": Entry(_sequence(), ("books",))})
    with pytest.raises(ValueError, match=rf"propagation missing .*{missing}"):
        check_board(REGISTRY, bad)


def test_group_handler_consistency_with_propagation() -> None:
    spec = _linked()
    short = replace(spec.propagation, root=spec.propagation.root[:-1])
    with pytest.raises(ValueError, match="all.*call 13 absent from propagation"):
        check_board(REGISTRY, replace(spec, propagation=short))
    books = EventId(3)
    plan = ExecutionPlan(
        (ExecutionFrame(books, (NodeItem(LOG),)),),
        {LOG: EventHandler(books)},
        {},
        frozenset({books}),
    )
    with pytest.raises(ValueError, match="books.*call 13 changed handler role"):
        check_board(REGISTRY, replace(
            spec, events={**spec.events, books: BOOKS},
            entries={**spec.entries, "books": Entry(plan, ("books",))},
        ))


@pytest.mark.parametrize("kind", ["tensor", "aggregate_tensor"])
def test_native_calls_reject_tensors_without_dimensions(kind: str) -> None:
    reads: dict[str, Ref | tuple[Ref, ...]] = {
        "input": Ref(BOOKS) if kind == "tensor" else (Ref(BOOKS),)
    }
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [{"name": "Reader", "cpp_type": "Reader", "methods": [
            {"name": "init", "kind": "init"},
            {"name": "compute", "kind": "compute", "ports": [
                {"name": "input", "access": "read", "type": "F64", "kind": kind},
            ]},
        ]}],
    })
    plan = _sequence(COMPUTE)
    spec = BoardSpec(
        instances={0: Instance("Reader", reads)}, externals={"books": Buffer("F64", 2)},
        buffers={}, events={}, outputs={}, propagation=plan,
        calls={COMPUTE: Method(0, "compute")}, entries={"all": Entry(plan, ("books",))},
    )
    with pytest.raises(ValueError, match=f"unsupported native port 'input': {kind}"):
        check_board(registry, spec)


def test_projected_copy_checks_assignability_of_the_selected_type() -> None:
    types = tuple(
        t.model_copy(update={"copy_assignable": False}) if t.name == "F64" else t
        for t in REGISTRY.types
    )
    with pytest.raises(ValueError, match="F64 is not copy assignable"):
        check_board(REGISTRY.model_copy(update={"types": types}), _copy_board())


def test_structural_constants_and_parameter_metadata_invariants() -> None:
    registry = registry_with_constant_f64(REGISTRY)
    spec = _structural("ConstantF64", StructuralScalar("f64", -0.0))
    board = check_board(registry, spec)
    literal = OutputRef(9, "output")
    assert set(board.nodes) == {9} and not board.methods and literal not in board.candidates
    assert board.type_of(Ref(literal)) == ValueType.plain("F64")
    assert board.access[COPY] == Access((literal,))
    with pytest.raises(ValueError, match="cannot place immutable output"):
        check_board(registry, replace(spec, in_place={literal: Ref(PRICES, 0)}))
    with pytest.raises(ValueError, match="before construction"):
        check_board(registry, replace(spec, init_copies={0: (COPY,)}))
    with pytest.raises(ValueError, match="eliminated parameter owner 9"):
        check_board(registry, replace(spec, dead_params=frozenset({9})))
    with pytest.raises(ValueError, match="unknown node 8"):
        check_board(registry, replace(spec, unique_names={"old": 8}))


@pytest.mark.parametrize(("arguments", "error"), [
    ({}, "missing required NTTP argument"),
    ({"value": StructuralScalar("f64", 1), "other": StructuralScalar("f64", 2)},
     "unexpected NTTP argument"),
    ({"value": StructuralScalar("u64", 1)}, "expected f64, got StructuralScalar"),
])
def test_board_checks_template_arguments(
    arguments: dict[str, StructuralValue], error: str,
) -> None:
    spec = _structural("ConstantF64", StructuralScalar("f64", 1))
    instance = replace(spec.instances[9], nttp_args=arguments)
    with pytest.raises(ValueError, match=error):
        check_board(registry_with_constant_f64(REGISTRY), replace(spec, instances={9: instance}))
