"""Bindings use plan call IDs, not construction positions or the payload's producer."""

from dataclasses import replace
from typing import Any, cast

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
    RegistrySpec,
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
from tests.emit import REGISTRY_PATH

REGISTRY = load_registry_schema(REGISTRY_PATH)
TICK, ALERT = EventId(1), EventId(2)
MARK, COMPUTE, JOIN, LOG = map(NodeId, (10, 11, 12, 13))
PULSE, LAST = OutputRef(0, "pulse"), OutputRef(1, "last")
TICKS, BOOKS = ExternalRef("tick"), ExternalRef("books")


def _sequence(*calls: NodeId) -> ExecutionPlan:
    return ExecutionPlan(
        tuple(NodeItem(call) for call in calls), {call: PlainNode() for call in calls},
        {}, frozenset(),
    )


def _linked() -> BoardSpec:
    plan = ExecutionPlan(
        root=(
            ExecutionFrame(TICK, (NodeItem(MARK), NodeItem(COMPUTE))),
            NodeItem(JOIN),
            CutContinuation(),
            ExecutionFrame(ALERT, (NodeItem(LOG),)),
        ),
        node_types={
            MARK: EventHandler(TICK),
            COMPUTE: PlainNode((ALERT,)),
            JOIN: PlainNode((ALERT,)),
            LOG: EventHandler(ALERT),
        },
        events={ALERT: JOIN},
        external_events=frozenset({TICK}),
    )
    price = Ref(BOOKS, 1, ("bid", "price"))
    return BoardSpec(
        instances={
            0: Instance("Pulse", {"input": price}),
            1: Instance("EventLogger", {"log": price}),
        },
        externals={"books": Buffer("BBO", 2), "tick": "Unit"},
        buffers={},
        calls={MARK: None, COMPUTE: Method(0, "compute"), JOIN: None, LOG: Method(1, "on_log")},
        events={TICK: TICKS, ALERT: PULSE},
        outputs={"price": Ref(LAST)},
        output_events={"price": PULSE},
        entries={"all": Entry(plan, ("books", "tick")), "ticks": Entry(plan, ("tick",))},
        propagation=plan,
    )


def test_unit_trigger_with_unrelated_projected_payload_and_scoped_clears() -> None:
    spec = _linked()
    board = check_board(REGISTRY, spec)
    assert {i: n.name for i, n in board.nodes.items()} == {0: "Pulse", 1: "EventLogger"}
    assert {i: m.name for i, m in board.methods.items()} == {COMPUTE: "compute", LOG: "on_log"}
    assert board.type_of(Ref(BOOKS, 1, ("bid", "price"))) == ValueType.plain("F64")
    assert board.types[PULSE] == ValueType.plain("Unit")
    assert board.access[COMPUTE] == Access((), (PULSE,), (ALERT,))
    assert board.access[JOIN] is None


def test_no_id_required_for_an_unguarded_event_output() -> None:
    spec = _linked()
    plan = _sequence(COMPUTE)
    board = check_board(
        REGISTRY,
        replace(
            spec,
            entries={"all": Entry(plan, ("books", "tick"))},
            calls={COMPUTE: Method(0, "compute")},
            events={},
            propagation=plan,
        ),
    )
    assert board.types[PULSE] == ValueType.plain("Unit")


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        (replace(_linked(), events={TICK: TICKS}), "missing event binding"),
        (replace(_linked(), events={TICK: TICKS, ALERT: LAST}), "invalid trigger"),
        (replace(_linked(), events={TICK: PULSE, ALERT: TICKS}), "external event"),
        (replace(_linked(), output_events={"price": LAST}), "invalid output event"),
        (replace(_linked(), output_events={"absent": TICKS}), "invalid output event"),
        (replace(_linked(), in_place={PULSE: Ref(TICKS)}), "event output"),
    ],
)
def test_flags_are_not_arbitrary_payload_locations(spec: BoardSpec, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, spec)


@pytest.mark.parametrize("clears", [("tick", "tick"), ("tick", "absent")])
def test_entry_rejects_duplicate_or_unknown_clears(clears: tuple[str, ...]) -> None:
    spec = _linked()
    group = replace(spec.entries["ticks"], clears=clears)
    with pytest.raises(ValueError, match="invalid external clears.*ticks"):
        check_board(REGISTRY, replace(spec, entries={**spec.entries, "ticks": group}))


def test_group_cannot_leave_its_guard_set() -> None:
    spec = _linked()
    group = replace(spec.entries["ticks"], clears=("books",))
    with pytest.raises(ValueError, match="ticks.*clear external"):
        check_board(REGISTRY, replace(spec, entries={**spec.entries, "ticks": group}))


def test_entry_with_synthetic_producer_still_needs_a_writer() -> None:
    spec = _linked()
    ticks = spec.entries["ticks"]
    plan = replace(
        ticks.plan, root=(NodeItem(JOIN), ExecutionFrame(ALERT, (NodeItem(LOG),))),
        node_types={JOIN: PlainNode((ALERT,)), LOG: EventHandler(ALERT)},
    )
    with pytest.raises(ValueError, match="ticks missing writer"):
        check_board(REGISTRY, replace(
            spec, entries={**spec.entries, "ticks": replace(ticks, plan=plan)},
        ))


def test_real_producer_cannot_test_another_instances_flag() -> None:
    spec = _linked()
    other = NodeId(20)
    plan = ExecutionPlan(
        (NodeItem(COMPUTE), NodeItem(other), ExecutionFrame(ALERT, (NodeItem(LOG),))),
        {COMPUTE: PlainNode((ALERT,)), other: PlainNode(), LOG: EventHandler(ALERT)},
        {ALERT: COMPUTE}, frozenset(),
    )
    spec = replace(
        spec, instances={
            **spec.instances, 2: Instance("Pulse", {"input": Ref(BOOKS, 0, ("bid", "price"))}),
        },
        calls={
            COMPUTE: Method(0, "compute"), other: Method(2, "compute"), LOG: Method(1, "on_log"),
        },
        events={ALERT: OutputRef(2, "pulse")}, propagation=plan,
        entries={"all": Entry(plan, ("tick", "books"))},
    )
    with pytest.raises(ValueError, match="producer of event 2 does not write"):
        check_board(REGISTRY, spec)


def test_missing_synthetic_is_not_an_implicit_noop() -> None:
    spec = _linked()
    calls = dict(spec.calls)
    del calls[MARK]
    with pytest.raises(ValueError, match="missing call binding 10"):
        check_board(REGISTRY, replace(spec, calls=calls))


@pytest.mark.parametrize("method", [Method(1, "init"), Method(-1, "on_log"), Method(0, "other")])
def test_only_runtime_methods_can_be_scheduled(method: Method) -> None:
    spec = _linked()
    with pytest.raises(ValueError, match="runtime method"):
        check_board(REGISTRY, replace(spec, calls={**spec.calls, LOG: method}))


def test_compute_cannot_replace_a_handler() -> None:
    spec = _linked()
    calls = {**spec.calls, COMPUTE: None, MARK: Method(0, "compute")}
    with pytest.raises(ValueError, match="handler role"):
        check_board(REGISTRY, replace(spec, calls=calls))


@pytest.mark.parametrize(
    ("reads", "error"),
    [
        ({}, "missing input"),
        ({"input": Ref(LAST), "typo": Ref(LAST)}, "unknown inputs"),
        ({"input": Ref(TICKS)}, "expects F64"),
        ({"input": Ref(BOOKS)}, "expected element index"),
        ({"input": Ref(BOOKS, -1)}, "invalid element index"),
        ({"input": Ref(BOOKS, 1, ("ask", "missing"))}, "unknown field Level.missing"),
        ({"input": Ref(LAST, 0)}, "invalid element index"),
    ],
)
def test_read_port_contract(reads: dict[str, Ref], error: str) -> None:
    spec = _linked()
    instances = {0: Instance("Pulse", reads), 1: spec.instances[1]}
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, replace(spec, instances=instances))


POINT = OutputRef(0, "point")
POINTS, PRICES = BufferRef(0), BufferRef(9)
POINT_X = Ref(POINT, fields=("x",))
COPY = NodeId(30)
STRIDED = Copy(
    Ref(BOOKS, 1, ("ask", "price")), Ref(PRICES, 0), count=2, source_stride=2, target_stride=3
)


def _copy_board(copy: Copy = STRIDED) -> BoardSpec:
    plan = _sequence(COMPUTE, COPY)
    return BoardSpec(
        instances={0: Instance("PointProducer", {})},
        externals={"books": Buffer("BBO", 4)},
        buffers={POINTS: Buffer("Point2D", 2), PRICES: Buffer("F64", 4)},
        in_place={POINT: Ref(POINTS, 1)},
        calls={COMPUTE: Method(0, "compute"), COPY: copy},
        events={},
        outputs={"prices": Ref(PRICES), "x": POINT_X},
        entries={"all": Entry(plan, ("books",))},
        propagation=plan,
        init_copies={1: (COPY,)},
    )


def test_in_place_projection_is_a_buffer_read_for_copies_and_consumers() -> None:
    spec = _copy_board(Copy(POINT_X, Ref(PRICES, 0)))
    instances = {**spec.instances, 1: Instance("EventLogger", {"log": POINT_X})}
    plan = ExecutionPlan(
        (ExecutionFrame(TICK, (NodeItem(LOG),)),),
        {LOG: EventHandler(TICK)}, {}, frozenset({TICK}),
    )
    board = check_board(REGISTRY, replace(
        spec, instances=instances, calls={**spec.calls, LOG: Method(1, "on_log")},
        events={TICK: BOOKS}, entries={"all": Entry(plan, ("books",))},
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
    assert board.resolve(source) == Ref(POINTS, 1)
    assert board.access[COPY] == Access()
    with pytest.raises(ValueError, match="init copy .*before construction"):
        check_board(REGISTRY, replace(spec, init_copies={0: (COPY,)}))


def test_resolution_does_not_follow_later_mutations_of_the_input_mapping() -> None:
    destinations = {POINT: Ref(POINTS, 1)}
    board = check_board(REGISTRY, replace(_copy_board(), in_place=destinations))
    destinations.clear()
    assert board.resolve(POINT_X) == Ref(POINTS, 1, ("x",))


@pytest.mark.parametrize(
    ("copy", "error"),
    [
        (replace(STRIDED, source_stride=3), "out of bounds"),
        (replace(STRIDED, target_stride=4), "out of bounds"),
        (replace(STRIDED, source_stride=0), "positive"),
        (replace(STRIDED, count=0), "positive"),
        (replace(STRIDED, count=True), "positive"),
        (replace(STRIDED, source_stride=2**64), "positive"),
        (replace(STRIDED, target=Ref(PRICES, False)), "invalid element index"),
        (Copy(Ref(POINT), Ref(PRICES, 0)), "type mismatch"),
        (Copy(Ref(POINT), Ref(POINTS, 1)), "distinct storage elements"),
        (Copy(Ref(PRICES, 0), Ref(PRICES, 0)), "distinct storage elements"),
        (Copy(Ref(PRICES, 0), Ref(PRICES, 2), count=2), "distinct storage roots"),
        (Copy(Ref(POINTS, 0), Ref(POINTS, 1)), "overlapping writes"),
        (Copy(POINT_X, Ref(BOOKS, 0)), "owned buffer"),
        (Copy(POINT_X, Ref(POINT)), "owned buffer"),
        (Copy(STRIDED.source, Ref(POINTS, 0, ("x",))), "whole owned buffer"),
        (Copy(POINT_X, Ref(PRICES, 0), count=2), "explicit element indices"),
        (Copy(Ref(POINT, 0), Ref(POINTS, 0)), "invalid element index"),
    ],
)
def test_copy_checks_physical_locations(copy: Copy, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, _copy_board(copy))


@pytest.mark.parametrize("target", [Ref(BOOKS, 0), Ref(POINTS), Ref(POINT), Ref(PRICES, 0)])
def test_in_place_output_requires_owned_element_of_the_right_type(target: Ref) -> None:
    with pytest.raises(ValueError, match="whole owned buffer|type mismatch"):
        check_board(REGISTRY, replace(_copy_board(), in_place={POINT: target}))


def test_in_place_output_cannot_claim_a_field_even_if_the_type_matches() -> None:
    spec = _copy_board()
    instances = {0: Instance("Interleaved", {"input": Ref(PRICES, 0)})}
    dest = {OutputRef(0, "negated"): Ref(POINTS, 0, ("x",))}
    with pytest.raises(ValueError, match="whole owned buffer"):
        check_board(REGISTRY, replace(spec, instances=instances, in_place=dest, outputs={}))


def test_in_place_outputs_cannot_share_an_element() -> None:
    spec = _copy_board()
    instances = {0: Instance("Interleaved", {"input": Ref(PRICES, 0)})}
    left, right = OutputRef(0, "negated"), OutputRef(0, "doubled")
    spec = replace(spec, instances=instances, outputs={"result": Ref(PRICES)})
    distinct = {left: Ref(PRICES, 1), right: Ref(PRICES, 2)}
    board = check_board(REGISTRY, replace(spec, in_place=distinct))
    assert board.resolve(Ref(right)) == Ref(PRICES, 2)
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, replace(spec, in_place={**distinct, right: Ref(PRICES, 1)}))


@pytest.mark.parametrize("initialize", [True, False])
def test_strided_copy_cannot_overwrite_an_in_place_output(initialize: bool) -> None:
    spec = _copy_board()
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, replace(
            spec, instances={0: Instance("Constant", {})}, outputs={"result": Ref(PRICES)},
            calls={COPY: STRIDED}, in_place={OutputRef(0, "output"): Ref(PRICES, 3)},
            init_copies={1: (COPY,)} if initialize else {}, propagation=_sequence(COPY),
            entries={"all": Entry(_sequence(), ("books",))},
        ))


def test_init_copies_at_one_boundary_run_in_tuple_order() -> None:
    spec = _copy_board()
    final, save = BufferRef(11), NodeId(31)
    plan = _sequence(COMPUTE, COPY, save)
    spec = replace(
        spec,
        calls={**spec.calls, save: Copy(Ref(PRICES, 3), Ref(final, 0))},
        buffers={**spec.buffers, final: Buffer("F64", 1)},
        entries={"all": Entry(plan, ("books",))},
        init_copies={1: (COPY, save)},
        propagation=plan,
    )
    assert check_board(REGISTRY, spec).type_of(Ref(final, 0)) == ValueType.plain("F64")
    with pytest.raises(ValueError, match="init copy 31 .*before construction"):
        check_board(REGISTRY, replace(spec, init_copies={1: (save, COPY)}))


@pytest.mark.parametrize(
    "copies", [{2: (COPY,)}, {1: (COMPUTE,)}, {0: (NodeId(999),)}, {0: (COPY,), 1: (COPY,)}]
)
def test_invalid_construction_copy(copies: dict[int, tuple[NodeId, ...]]) -> None:
    with pytest.raises(ValueError, match="init copy"):
        check_board(REGISTRY, replace(_copy_board(), init_copies=copies))


@pytest.mark.parametrize("in_place", [True, False])
def test_init_copy_cannot_read_a_projected_output_before_its_producer(in_place: bool) -> None:
    spec = _copy_board(Copy(POINT_X, Ref(PRICES, 0)))
    if not in_place:
        spec = replace(spec, in_place={})
    with pytest.raises(ValueError, match="init copy .*before construction"):
        check_board(REGISTRY, replace(spec, init_copies={0: (COPY,)}))


def test_strided_init_copy_checks_only_the_elements_it_reads() -> None:
    copy = Copy(Ref(POINTS, 0, ("x",)), Ref(PRICES, 0), count=2)
    spec = replace(
        _copy_board(copy),
        buffers={POINTS: Buffer("Point2D", 3), PRICES: Buffer("F64", 4)},
        init_copies={0: (COPY,)},
    )
    with pytest.raises(ValueError, match="init copy .*before construction"):
        check_board(REGISTRY, spec)
    check_board(
        REGISTRY, replace(spec, calls={**spec.calls, COPY: replace(copy, source_stride=2)})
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


def test_strides_only_on_mapped_reads() -> None:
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


def test_init_can_read_a_copied_buffer_but_not_a_later_instance() -> None:
    spec = _copy_board()
    seed_input = Ref(PRICES, 3)
    instances = {
        **spec.instances, 9: Instance("Seed", {"seed": seed_input}), 2: Instance("Constant", {}),
    }
    spec = replace(spec, instances=instances)
    assert check_board(WITH_SEED, spec).type_of(seed_input) == ValueType.plain("F64")
    for copies in ({2: (COPY,)}, {}):
        with pytest.raises(ValueError, match="init of instance 9 .*before construction"):
            check_board(WITH_SEED, replace(spec, init_copies=copies))
    later = Instance("Seed", {"seed": Ref(OutputRef(2, "output"))})
    with pytest.raises(ValueError, match="before construction"):
        check_board(WITH_SEED, replace(spec, instances={**instances, 9: later}))


def test_init_cannot_read_an_in_place_field_before_compute() -> None:
    spec = _copy_board()
    seed = Instance("Seed", {"seed": POINT_X})
    with pytest.raises(ValueError, match="init of instance 9 .*before construction"):
        check_board(WITH_SEED, replace(spec, instances={9: seed, **spec.instances}))
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(WITH_SEED, replace(spec, instances={**spec.instances, 9: seed}))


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
    # No producer for points[0]: the initializer can observe its default invalid value.
    assert check_board(WITH_SEED, spec).type_of(Ref(final, 0)) == ValueType.plain("F64")
    # points[1] is written only by compute. Copying it twice doesn't make it initialized.
    calls = {**spec.calls, save: Copy(Ref(PRICES, 3), Ref(final, 0))}
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(WITH_SEED, replace(spec, calls=calls))


def test_default_group_is_required_and_clears_every_external() -> None:
    spec = _copy_board()
    with pytest.raises(ValueError, match="missing default entry"):
        check_board(REGISTRY, replace(spec, entries={}))
    with pytest.raises(ValueError, match="default entry must clear"):
        check_board(REGISTRY, replace(spec, entries={"all": Entry(spec.propagation, ())}))


def test_sparse_identical_instances_remain_distinct_when_only_one_escapes() -> None:
    high = 2**64 - 1
    left, right = OutputRef(high, "output"), OutputRef(2, "output")
    add = Instance("Add", {"a": Ref(OutputRef(9, "output")), "b": Ref(OutputRef(9, "output"))})
    plan = _sequence(COMPUTE, MARK, COPY)
    spec = BoardSpec(
        instances={9: Instance("Constant", {}), high: add, 2: add},
        externals={}, buffers={PRICES: Buffer("F64", 1)},
        calls={
            COMPUTE: Method(high, "compute"),
            MARK: Method(2, "compute"),
            COPY: Copy(Ref(right), Ref(PRICES, 0)),
        },
        events={}, outputs={"sum": Ref(left), "gather": Ref(PRICES)},
        entries={"all": Entry(_sequence(), ())}, propagation=plan,
        dead_params=frozenset({0, 5, 20}),
        unique_names={"9": 2, "constant": 9, "also": 9, "removed": 20},
    )
    board = check_board(REGISTRY, spec)
    assert list(board.nodes) == [9, high, 2]
    assert board.resolve(Ref(left)) == Ref(left)
    assert board.candidates == {right: ValueType.plain("F64")}
    assert board.access[COPY] == Access((right,))
    assert board.access[MARK] == Access((OutputRef(9, "output"),) * 2, (right,))


@pytest.mark.parametrize("missing", [COMPUTE, COPY])
def test_propagation_covers_every_compute_and_copy(missing: NodeId) -> None:
    spec = _copy_board()
    plan = replace(spec.propagation, root=(NodeItem(COPY if missing == COMPUTE else COMPUTE),))
    with pytest.raises(ValueError, match=rf"propagation missing .*{missing}"):
        check_board(REGISTRY, replace(
            spec, propagation=plan, entries={"all": Entry(_sequence(), ("books",))},
        ))


def test_propagation_cannot_omit_a_compute_binding() -> None:
    plan = _sequence(COPY)
    spec = replace(
        _copy_board(), calls={COPY: STRIDED}, propagation=plan,
        entries={"all": Entry(plan, ("books",))},
    )
    with pytest.raises(ValueError, match="missing compute binding"):
        check_board(REGISTRY, spec)


def test_group_may_not_add_a_handler_missing_from_propagation() -> None:
    spec = _linked()
    plan = replace(spec.propagation, root=spec.propagation.root[:-1])
    with pytest.raises(ValueError, match="all.*call 13 absent from propagation"):
        check_board(REGISTRY, replace(spec, propagation=plan))


@pytest.mark.parametrize(
    ("plan", "error"),
    [
        (_sequence(NodeId(99)), "missing call binding 99"),
        (
            replace(_linked().propagation, node_types={
                **_linked().propagation.node_types, MARK: PlainNode(),
            }),
            "call 10 changed handler role",
        ),
    ],
)
def test_malformed_group_reports_entry_and_call_or_event(plan: ExecutionPlan, error: str) -> None:
    spec = _linked()
    group = replace(spec.entries["ticks"], plan=plan)
    with pytest.raises(ValueError, match=f"ticks.*{error}"):
        check_board(REGISTRY, replace(spec, entries={**spec.entries, "ticks": group}))


def test_handler_trigger_is_not_interchangeable_with_another_external() -> None:
    spec = _linked()
    books = EventId(3)
    plan = ExecutionPlan(
        (ExecutionFrame(books, (NodeItem(LOG),)),),
        {LOG: EventHandler(books)}, {}, frozenset({books}),
    )
    with pytest.raises(ValueError, match="books.*call 13 changed handler role"):
        check_board(REGISTRY, replace(
            spec, events={**spec.events, books: BOOKS},
            entries={**spec.entries, "books": Entry(plan, ("books",))},
        ))


def test_bound_board_mappings_are_read_only() -> None:
    board = check_board(REGISTRY, _linked())
    for mapping in (board.nodes, board.methods, board.access, board.candidates, board.types):
        with pytest.raises(TypeError):
            cast(Any, mapping)[PULSE] = "BOGUS"


@pytest.mark.parametrize("trigger", [PULSE, TICKS])
def test_each_event_binds_a_distinct_trigger(trigger: OutputRef | ExternalRef) -> None:
    spec = _linked()
    with pytest.raises(ValueError, match="share a trigger"):
        check_board(REGISTRY, replace(spec, events={**spec.events, EventId(99): trigger}))


def test_duplicate_physical_method_is_not_a_second_instance() -> None:
    spec = _copy_board()
    with pytest.raises(ValueError, match="call 10 .*duplicate runtime method"):
        check_board(REGISTRY, replace(
            spec, calls={**spec.calls, MARK: Method(0, "compute")},
            propagation=_sequence(COMPUTE, MARK, COPY),
        ))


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


@pytest.mark.parametrize("kind", ["tensor", "aggregate_tensor"])
def test_native_calls_reject_tensors_without_dimensions(kind: str) -> None:
    port = {"name": "input", "access": "read", "type": "F64", "kind": kind}
    method = {"name": "compute", "kind": "compute", "ports": [port]}
    reads: dict[str, Ref | tuple[Ref, ...]] = {
        "input": Ref(BOOKS) if kind == "tensor" else (Ref(BOOKS),)
    }
    registry = load_registry_schema({
        "schema_version": 2,
        "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
        "nodes": [{"name": "Reader", "cpp_type": "Reader", "methods": [
            {"name": "init", "kind": "init"}, method,
        ]}],
    })
    plan = _sequence(COMPUTE)
    spec = BoardSpec(
        instances={0: Instance("Reader", reads)},
        externals={"books": Buffer("F64", 2)}, buffers={}, events={}, outputs={}, propagation=plan,
        calls={COMPUTE: Method(0, "compute")},
        entries={"all": Entry(plan, ("books",))},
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


def _registry_with_constants() -> RegistrySpec:
    extra = load_registry_schema(
        {
            "schema_version": 2,
            "types": [
                {"name": "F64", "cpp_type": "double", "kind": "builtin"},
                {"name": "F32", "cpp_type": "float", "kind": "builtin"},
            ],
            "nodes": [
                {
                    "name": "ConstantF64",
                    "cpp_type": "tapeout::ConstantF64",
                    "cpp_header": "tapeout/constant.hpp",
                    "has_state": False,
                    "nttp_params": [
                        {"name": "value", "cpp_type": "double", "type": "f64"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "output",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F64",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                },
                {
                    "name": "ConstantF32",
                    "cpp_type": "tapeout::ConstantF32",
                    "cpp_header": "tapeout/constant.hpp",
                    "has_state": False,
                    "nttp_params": [
                        {"name": "value", "cpp_type": "float", "type": "f32"},
                    ],
                    "methods": [
                        {
                            "kind": "init",
                            "name": "init",
                            "is_static": True,
                            "ports": [
                                {
                                    "name": "output",
                                    "access": "write",
                                    "kind": "scalar",
                                    "type": "F32",
                                    "immutable": True,
                                },
                            ],
                        }
                    ],
                },
            ],
        }
    )
    f32 = extra.type_map()["F32"]
    return REGISTRY.model_copy(
        update={
            "types": (*REGISTRY.types, f32),
            "nodes": (*REGISTRY.nodes, *extra.nodes),
        }
    )


def _structural(definition: str, value: StructuralValue, value_type: str = "F64") -> BoardSpec:
    literal = Ref(OutputRef(9, "output"))
    return BoardSpec(
        instances={9: Instance(definition, {}, {"value": value})},
        externals={},
        buffers={PRICES: Buffer(value_type, 1)},
        events={},
        outputs={"literal": literal, "gathered": Ref(PRICES)},
        calls={COPY: Copy(literal, Ref(PRICES, 0))},
        init_copies={1: (COPY,)},
        entries={"all": Entry(_sequence(), ())},
        propagation=_sequence(COPY),
    )


def test_structural_constants_are_immutable_values_not_parameterized_instances() -> None:
    registry = _registry_with_constants()
    spec = _structural("ConstantF64", StructuralScalar("f64", -0.0))
    board = check_board(registry, spec)
    literal = OutputRef(9, "output")
    assert set(board.nodes) == {9} and not board.methods
    assert board.type_of(Ref(literal)) == ValueType.plain("F64")
    assert board.access[COPY] == Access((literal,))
    assert literal not in board.candidates
    with pytest.raises(ValueError, match="cannot place immutable output"):
        check_board(registry, replace(spec, in_place={literal: Ref(PRICES, 0)}))
    with pytest.raises(ValueError, match="before construction"):
        check_board(registry, replace(spec, init_copies={0: (COPY,)}))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "2.0"])
def test_structural_value_requires_a_finite_float(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="finite float|expected float"):
        StructuralScalar("f64", bad)
    with pytest.raises(TypeError, match="must be a StructuralValue"):
        Instance("ConstantF64", {}, {"value": bad})


def test_structural_value_must_fit_the_registered_float_type() -> None:
    registry = _registry_with_constants()
    spec = _structural("ConstantF32", StructuralScalar("f32", 1.0 + 2**-25), "F32")
    assert check_board(registry, spec).type_of(Ref(PRICES)) == ValueType.plain("F32")
    with pytest.raises(ValueError, match="overflows target float"):
        StructuralScalar("f32", 1e100)
    with pytest.raises(ValueError, match=r"expected f32, got StructuralScalar\('f64'\)"):
        check_board(registry, _structural("ConstantF32", StructuralScalar("f64", 1e100), "F32"))


def _parameter_board(live_id: int, dead_id: int) -> BoardSpec:
    plan = _sequence()
    return BoardSpec(
        instances={live_id: Instance("Constant", {})}, dead_params=frozenset({dead_id}),
        externals={}, buffers={}, calls={}, events={}, outputs={},
        entries={"all": Entry(plan, ())}, propagation=plan,
    )


@pytest.mark.parametrize(("live_id", "dead_id"), [(0, 2**64 - 1), (2**64 - 1, 0)])
def test_parameter_ids_accept_both_uint64_boundaries(live_id: int, dead_id: int) -> None:
    spec = _parameter_board(live_id, dead_id)
    spec = replace(spec, unique_names={"current": live_id, "removed": dead_id})
    assert tuple(check_board(REGISTRY, spec).nodes) == (live_id,)


@pytest.mark.parametrize("bad_id", [-1, 2**64, True, False, 1.5, "1"])
def test_invalid_live_and_dead_parameter_ids_report_the_value(bad_id: Any) -> None:
    for spec in (_parameter_board(bad_id, 2), _parameter_board(2, bad_id)):
        with pytest.raises(ValueError, match="unsigned 64-bit") as exc:
            check_board(REGISTRY, spec)
        assert f"got {bad_id!r}" in str(exc.value)


@pytest.mark.parametrize("bad_id", [True, False, 1.0])
def test_unique_name_requires_an_integer_even_if_the_id_compares_equal(bad_id: Any) -> None:
    spec = _parameter_board(1, 0)
    with pytest.raises(ValueError, match="unsigned 64-bit") as exc:
        check_board(REGISTRY, replace(spec, unique_names={"alias": bad_id}))
    assert f"got {bad_id!r}" in str(exc.value)


def test_parameter_metadata_cannot_redirect_unknown_or_live_ids_to_eliminated_nodes() -> None:
    registry = _registry_with_constants()
    spec = _structural("ConstantF64", StructuralScalar("f64", 1.0))
    with pytest.raises(ValueError, match="eliminated parameter owner 9"):
        check_board(registry, replace(spec, dead_params=frozenset({9})))
    with pytest.raises(ValueError, match="unknown node 8"):
        check_board(registry, replace(spec, unique_names={"old": 8}))


@pytest.mark.parametrize("size", [True, -1, 0, 2**64])
def test_buffer_sizes_must_be_positive_and_representable(size: int) -> None:
    with pytest.raises(ValueError, match="buffer size"):
        check_board(REGISTRY, replace(_copy_board(), buffers={PRICES: Buffer("F64", size)}))


def test_only_real_ports_may_own_an_in_place_element() -> None:
    with pytest.raises(ValueError, match="registered method output"):
        check_board(REGISTRY, replace(_copy_board(), in_place={LAST: Ref(PRICES, 0)}))
