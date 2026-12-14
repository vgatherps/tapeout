"""Bindings use plan call IDs, not construction positions or the payload's producer."""

from dataclasses import replace
from typing import Any

import pytest

from tapeout.codegen.registry import MethodSpec, PortSpec, RegistrySpec, load_registry
from tapeout.emit.bindings import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    StructuralConstant,
    ViewRef,
    check_board,
)
from tapeout.emit.storage import Access
from tapeout.ir.refs import ExternalRef, OutputRef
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

REGISTRY = load_registry(REGISTRY_PATH)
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
    assert board.type_of(Ref(BOOKS, 1, ("bid", "price"))) == "F64"
    assert board.types[PULSE] == "Unit"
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
    assert board.types[PULSE] == "Unit"


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        (replace(_linked(), events={TICK: TICKS}), "missing event binding"),
        (replace(_linked(), events={TICK: TICKS, ALERT: LAST}), "invalid trigger"),
        (replace(_linked(), events={TICK: PULSE, ALERT: PULSE}), "external event"),
        (replace(_linked(), output_events={"price": LAST}), "invalid output event"),
        (replace(_linked(), output_events={"absent": TICKS}), "invalid output event"),
        (replace(_linked(), aliases={PULSE: Ref(TICKS)}), "event output"),
    ],
)
def test_flags_are_not_arbitrary_payload_locations(spec: BoardSpec, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, spec)


def test_group_needs_its_own_writer_before_the_first_frame_even_with_a_join() -> None:
    spec = _linked()
    group = spec.entries["ticks"]
    plan = replace(group.plan, root=(*group.plan.root[1:], group.plan.root[0]))
    entries = {**spec.entries, "ticks": replace(group, plan=plan)}
    with pytest.raises(ValueError, match="ticks.*missing writer"):
        check_board(REGISTRY, replace(spec, entries=entries))


def test_writer_after_first_frame_would_change_a_reopened_guard() -> None:
    spec = _linked()
    plan = spec.entries["all"].plan
    later = NodeId(20)
    plan = replace(
        plan, root=(*plan.root, NodeItem(later)), node_types={**plan.node_types, later: PlainNode()}
    )
    with pytest.raises(ValueError, match="writes after first"):
        check_board(
            REGISTRY,
            replace(
                spec,
                calls={**spec.calls, later: Method(0, "compute")},
                propagation=plan,
                entries={"all": Entry(plan, ("books", "tick"))},
            ),
        )


def test_group_cannot_leave_its_guard_set() -> None:
    spec = _linked()
    group = replace(spec.entries["ticks"], clears=("books",))
    with pytest.raises(ValueError, match="ticks.*clear external"):
        check_board(REGISTRY, replace(spec, entries={**spec.entries, "ticks": group}))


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
    with pytest.raises(ValueError, match="handler role"):
        check_board(REGISTRY, replace(spec, calls={**spec.calls, LOG: Method(0, "compute")}))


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
POINTS, PRICES, VIEW = BufferRef(0), BufferRef(9), ViewRef(0)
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
        aliases={VIEW: Ref(POINT, fields=("x",)), POINT: Ref(POINTS, 1)},
        calls={COMPUTE: Method(0, "compute"), COPY: copy},
        events={},
        outputs={"prices": Ref(PRICES), "x": Ref(VIEW)},
        entries={"all": Entry(plan, ("books",))},
        propagation=plan,
        init_copies={1: (COPY,)},
    )


def test_in_place_output_and_projected_view_resolve_to_one_buffer_element() -> None:
    board = check_board(REGISTRY, _copy_board())
    assert board.resolve(Ref(VIEW)) == Ref(POINTS, 1, ("x",))
    assert board.types[POINT] == "Point2D"
    assert board.types[VIEW] == "F64"
    assert board.type_of(Ref(POINT, fields=("y",))) == "F64"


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
        (replace(STRIDED, source=Ref(VIEW)), "out of bounds"),
        (Copy(Ref(POINT), Ref(PRICES, 0)), "type mismatch"),
        (Copy(Ref(VIEW), Ref(POINTS, 0, ("y",))), "distinct storage"),
        (Copy(Ref(VIEW), Ref(BOOKS, 0, ("bid", "price"))), "owned buffer"),
    ],
)
def test_copy_checks_physical_locations(copy: Copy, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, _copy_board(copy))


@pytest.mark.parametrize("target", [Ref(BOOKS, 0), Ref(POINTS), Ref(PRICES, 0)])
def test_in_place_output_requires_owned_element_of_the_right_type(target: Ref) -> None:
    with pytest.raises(ValueError, match="owned Point2D buffer element"):
        check_board(REGISTRY, replace(_copy_board(), aliases={POINT: target}))


def test_in_place_writers_can_share_an_element_but_not_a_field() -> None:
    left, right = OutputRef(0, "negated"), OutputRef(0, "doubled")
    x, y = Ref(POINTS, 0, ("x",)), Ref(POINTS, 0, ("y",))
    spec = replace(
        _copy_board(),
        instances={0: Instance("Interleaved", {"input": Ref(PRICES, 0)})},
        aliases={left: x, right: y},
        outputs={"result": Ref(POINTS)},
    )
    assert check_board(REGISTRY, spec).resolve(Ref(right)) == y
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, replace(spec, aliases={left: x, right: x}))


@pytest.mark.parametrize("initialize", [True, False])
def test_copy_cannot_overwrite_a_field_of_an_in_place_output(initialize: bool) -> None:
    copy = replace(STRIDED, count=1, target=Ref(POINTS, 1, ("x",)))
    spec = _copy_board(copy)
    with pytest.raises(ValueError, match="overlapping writes"):
        check_board(REGISTRY, spec if initialize else replace(spec, init_copies={}))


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
    assert check_board(REGISTRY, spec).type_of(Ref(final, 0)) == "F64"
    with pytest.raises(ValueError, match="init copy 31 .*before construction"):
        check_board(REGISTRY, replace(spec, init_copies={1: (save, COPY)}))


def test_alias_cycle() -> None:
    with pytest.raises(ValueError, match="alias cycle"):
        check_board(REGISTRY, replace(_copy_board(), aliases={POINT: Ref(VIEW), VIEW: Ref(POINT)}))


@pytest.mark.parametrize(
    "copies", [{2: (COPY,)}, {1: (COMPUTE,)}, {0: (NodeId(999),)}, {0: (COPY,), 1: (COPY,)}]
)
def test_invalid_construction_copy(copies: dict[int, tuple[NodeId, ...]]) -> None:
    with pytest.raises(ValueError, match="init copy"):
        check_board(REGISTRY, replace(_copy_board(), init_copies=copies))


@pytest.mark.parametrize("in_place", [True, False])
def test_init_copy_cannot_read_a_projected_output_before_its_producer(in_place: bool) -> None:
    spec = _copy_board(Copy(Ref(VIEW), Ref(PRICES, 0)))
    if not in_place:
        spec = replace(spec, aliases={VIEW: Ref(POINT, fields=("x",))})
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


def test_init_can_read_a_copied_buffer_but_not_a_later_instance() -> None:
    init = MethodSpec("init", "init", True, None, (PortSpec("seed", "read", "scalar", "F64"),))
    seed = replace(REGISTRY.nodes[0], name="Seed", methods=(init,))
    registry = replace(REGISTRY, nodes=(*REGISTRY.nodes, seed))
    spec = _copy_board()
    constant = Instance("Constant", {})
    seed_input = Ref(PRICES, 3)
    spec = replace(
        spec, instances={**spec.instances, 9: Instance("Seed", {"seed": seed_input}), 2: constant}
    )
    assert check_board(registry, spec).type_of(seed_input) == "F64"
    with pytest.raises(ValueError, match="init of instance 9 .*copy at boundary 2"):
        check_board(registry, replace(spec, init_copies={2: (COPY,)}))
    with pytest.raises(ValueError, match="init of instance 9 .*without init copy 30"):
        check_board(registry, replace(spec, init_copies={}))
    later = Instance("Seed", {"seed": Ref(OutputRef(2, "output"))})
    with pytest.raises(ValueError, match="before construction"):
        check_board(registry, replace(spec, instances={**spec.instances, 9: later}))

    early = Instance("Seed", {"seed": Ref(VIEW)})
    with pytest.raises(ValueError, match="init of instance 9 .*before construction"):
        check_board(registry, replace(spec, instances={9: early, 0: spec.instances[0]}))
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(registry, replace(spec, instances={**spec.instances, 9: early}))
    # The early copy alone is legal. An initializer depending on it also needs
    # the pointed-to field to have been supplied during construction.
    copy = Copy(Ref(VIEW), seed_input)
    assert check_board(registry, _copy_board(copy)).type_of(seed_input) == "F64"
    with pytest.raises(ValueError, match="without an initializing writer"):
        check_board(registry, replace(spec, calls={**spec.calls, COPY: copy}))


def test_default_group_is_required_and_clears_every_external() -> None:
    spec = _copy_board()
    with pytest.raises(ValueError, match="missing default entry"):
        check_board(REGISTRY, replace(spec, entries={}))
    with pytest.raises(ValueError, match="default entry must clear"):
        check_board(REGISTRY, replace(spec, entries={"all": Entry(spec.propagation, ())}))


def test_sparse_identical_instances_remain_distinct_and_escape_through_views() -> None:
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
            COPY: Copy(Ref(ViewRef(3)), Ref(PRICES, 0)),
        },
        aliases={VIEW: Ref(left), ViewRef(3): Ref(right)},
        events={}, outputs={"sum": Ref(VIEW), "gather": Ref(PRICES)},
        entries={"all": Entry(_sequence(), ())}, propagation=plan,
        dead_params=frozenset({0, 5, 20}),
        unique_names={"9": 2, "constant": 9, "also": 9, "removed": 20},
    )
    board = check_board(REGISTRY, spec)
    assert list(board.nodes) == [9, high, 2]
    assert board.resolve(Ref(VIEW)) == Ref(left)
    assert board.candidates == {right: "F64"}
    assert board.access[COPY] == Access((right,))
    assert board.access[MARK] == Access((OutputRef(9, "output"),) * 2, (right,))


@pytest.mark.parametrize("missing", [COMPUTE, COPY])
def test_propagation_requires_scheduled_calls_not_metadata(missing: NodeId) -> None:
    spec = _copy_board()
    plan = replace(spec.propagation, root=(NodeItem(COPY if missing == COMPUTE else COMPUTE),))
    with pytest.raises(ValueError, match=rf"propagation missing .*{missing}"):
        check_board(REGISTRY, replace(spec, propagation=plan))


def test_propagation_cannot_omit_a_compute_binding() -> None:
    spec = replace(_copy_board(), calls={COPY: STRIDED}, propagation=_sequence(COPY))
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
        (replace(_linked().propagation, node_types={}), "missing role for call 10"),
        (replace(_linked().propagation, events={}), "missing producer for event 2"),
        (replace(_linked().propagation, events={ALERT: NodeId(99)}), "producer call binding 99"),
        (replace(_linked().propagation, events={ALERT: LOG}), "producer call 13 before"),
        (_sequence(JOIN, JOIN), "duplicate scheduled call 12"),
        (_sequence(NodeId(99)), "missing call binding 99"),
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
    with pytest.raises(ValueError, match="books.*call 13 changed handler trigger"):
        check_board(REGISTRY, replace(
            spec, events={**spec.events, books: BOOKS},
            entries={**spec.entries, "books": Entry(plan, ("books",))},
        ))


def test_bool_does_not_select_a_real_graph_node() -> None:
    spec = _linked()
    for bad in (
        replace(spec, calls={**spec.calls, LOG: Method(True, "on_log")}),
        replace(spec, outputs={"price": Ref(OutputRef(True, "last"))}),
        replace(spec, events={TICK: TICKS, ALERT: OutputRef(False, "pulse")}),
        replace(spec, aliases={ViewRef(7): Ref(OutputRef(True, "last"))}),
    ):
        with pytest.raises(ValueError, match="invalid graph node ID"):
            check_board(REGISTRY, bad)


def test_duplicate_physical_method_is_not_a_second_instance() -> None:
    spec = _copy_board()
    with pytest.raises(ValueError, match="call 10 duplicates method"):
        check_board(REGISTRY, replace(
            spec, calls={**spec.calls, MARK: Method(0, "compute")},
            propagation=_sequence(COMPUTE, MARK, COPY),
        ))


def test_copy_assignment_is_checked_on_the_selected_field() -> None:
    def registry_without_assignment(name: str) -> RegistrySpec:
        return replace(REGISTRY, types=tuple(
            replace(t, copy_assignable=False) if t.name == name else t for t in REGISTRY.types
        ))

    copy = Copy(Ref(BOOKS, 0, ("bid", "price")), Ref(POINTS, 0, ("x",)))
    spec = _copy_board(copy)
    with pytest.raises(ValueError, match="F64 is not copy assignable"):
        check_board(registry_without_assignment("F64"), spec)
    board = check_board(registry_without_assignment("Point2D"), spec)
    assert board.type_of(copy.target) == "F64"


def test_buffer_field_dependencies_are_disjoint_during_construction() -> None:
    seed = OutputRef(9, "output")
    source = Ref(POINTS, 0, ("x",))
    copy = Copy(source, Ref(PRICES, 1))
    spec = BoardSpec(
        instances={9: Instance("Constant", {})},
        buffers={POINTS: Buffer("Point2D", 1), PRICES: Buffer("F64", 2)},
        externals={}, outputs={"seed": Ref(PRICES, 1)}, events={},
        aliases={seed: Ref(POINTS, 0, ("y",))},
        calls={COPY: copy}, init_copies={0: (COPY,)},
        entries={"all": Entry(_sequence(), ())}, propagation=_sequence(COPY),
    )
    assert check_board(REGISTRY, spec).type_of(source) == "F64"
    with pytest.raises(ValueError, match="before construction of instance 9"):
        check_board(REGISTRY, replace(spec, aliases={seed: source}))


def _structural(constant: StructuralConstant) -> BoardSpec:
    literal = Ref(OutputRef(9, "output"))
    return BoardSpec(
        instances={9: constant}, externals={}, buffers={PRICES: Buffer(constant.type, 1)},
        events={}, outputs={"literal": literal, "gathered": Ref(PRICES)},
        calls={COPY: Copy(literal, Ref(PRICES, 0))}, init_copies={1: (COPY,)},
        entries={"all": Entry(_sequence(), ())}, propagation=_sequence(COPY),
    )


def test_structural_constants_are_immutable_values_not_parameterized_instances() -> None:
    spec = _structural(StructuralConstant("F64", -0.0))
    board = check_board(REGISTRY, spec)
    literal = OutputRef(9, "output")
    assert not board.nodes and not board.methods
    assert board.type_of(Ref(literal)) == "F64"
    assert board.access[COPY] == Access((literal,))
    assert literal not in board.candidates
    with pytest.raises(ValueError, match="registered method output"):
        check_board(REGISTRY, replace(spec, aliases={literal: Ref(PRICES, 0)}))
    with pytest.raises(ValueError, match="before construction of instance 9"):
        check_board(REGISTRY, replace(spec, init_copies={0: (COPY,)}))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "2.0"])
def test_structural_value_requires_a_finite_float(bad: Any) -> None:
    with pytest.raises(ValueError, match="instance 9.*finite float"):
        check_board(REGISTRY, _structural(StructuralConstant("F64", bad)))


def test_structural_value_must_fit_the_registered_float_type() -> None:
    f32 = replace(REGISTRY.type_map()["F64"], name="F32", cpp_type="float")
    registry = replace(REGISTRY, types=(*REGISTRY.types, f32))
    spec = _structural(StructuralConstant("F32", 0.1))
    assert check_board(registry, spec).type_of(Ref(PRICES)) == "F32"
    with pytest.raises(ValueError, match="overflows F32"):
        check_board(registry, _structural(StructuralConstant("F32", 1e100)))
    wrong = replace(REGISTRY, types=(*REGISTRY.types, replace(f32, cpp_type="double")))
    with pytest.raises(ValueError, match="structural constant type"):
        check_board(wrong, spec)


@pytest.mark.parametrize("bad", [True, -1, 2**64])
def test_graph_ids_must_be_unsigned_integers(bad: int) -> None:
    with pytest.raises(ValueError, match="graph node ID"):
        check_board(REGISTRY, replace(_copy_board(), instances={bad: Instance("Constant", {})}))


def test_parameter_metadata_cannot_redirect_unknown_or_live_ids_to_eliminated_nodes() -> None:
    spec = _structural(StructuralConstant("F64", 1.0))
    with pytest.raises(ValueError, match="eliminated parameter owner 9"):
        check_board(REGISTRY, replace(spec, dead_params=frozenset({9})))
    with pytest.raises(ValueError, match="unknown node 8"):
        check_board(REGISTRY, replace(spec, unique_names={"old": 8}))


@pytest.mark.parametrize("size", [True, -1, 0, 2**64])
def test_buffer_sizes_must_be_positive_and_representable(size: int) -> None:
    with pytest.raises(ValueError, match="buffer size"):
        check_board(REGISTRY, replace(_copy_board(), buffers={PRICES: Buffer("F64", size)}))


def test_only_real_ports_may_own_an_in_place_element() -> None:
    with pytest.raises(ValueError, match="registered method output"):
        check_board(REGISTRY, replace(_copy_board(), aliases={LAST: Ref(PRICES, 0)}))
