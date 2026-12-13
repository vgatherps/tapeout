"""Bindings use plan call IDs, not instance indices or the payload's producer."""

from dataclasses import replace

import pytest

from tapeout.codegen.registry import MethodSpec, PortSpec, load_registry
from tapeout.emit.bindings import (
    BoardSpec,
    Buffer,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    check_board,
)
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
        instances=(Instance("Pulse", {"input": price}), Instance("EventLogger", {"log": price})),
        externals={"books": Buffer("BBO", 2), "tick": "Unit"},
        buffers={},
        calls={MARK: None, COMPUTE: Method(0, "compute"), JOIN: None, LOG: Method(1, "on_log")},
        events={TICK: TICKS, ALERT: PULSE},
        outputs={"price": Ref(LAST)},
        output_events={"price": PULSE},
        entries={"all": Entry(plan, ("books", "tick")), "ticks": Entry(plan, ("tick",))},
    )


def test_unit_trigger_with_unrelated_projected_payload_and_scoped_clears() -> None:
    spec = _linked()
    board = check_board(REGISTRY, spec)
    assert [n.name for n in board.nodes] == ["Pulse", "EventLogger"]
    assert {i: m.name for i, m in board.methods.items()} == {COMPUTE: "compute", LOG: "on_log"}
    assert board.type_of(spec.instances[1].reads["log"]) == "F64"
    assert board.types[PULSE] == "Unit"


def test_no_id_required_for_an_unguarded_event_output() -> None:
    spec = _linked()
    plan = ExecutionPlan((NodeItem(COMPUTE),), {COMPUTE: PlainNode()}, {}, frozenset())
    board = check_board(
        REGISTRY,
        replace(
            spec,
            entries={"all": Entry(plan, ("books", "tick"))},
            calls={COMPUTE: Method(0, "compute")},
            events={},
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
    instances = (Instance("Pulse", reads), spec.instances[1])
    with pytest.raises(ValueError, match=error):
        check_board(REGISTRY, replace(spec, instances=instances))


POINT = OutputRef(0, "point")
POINTS, PRICES, VIEW = OutputRef(8, "points"), OutputRef(9, "prices"), OutputRef(10, "view")
COPY = NodeId(30)
STRIDED = Copy(
    Ref(BOOKS, 1, ("ask", "price")), Ref(PRICES, 0), count=2, source_stride=2, target_stride=3
)


def _copy_board(copy: Copy = STRIDED) -> BoardSpec:
    plan = ExecutionPlan(
        (NodeItem(COMPUTE), NodeItem(COPY)),
        {COMPUTE: PlainNode(), COPY: PlainNode()},
        {},
        frozenset(),
    )
    return BoardSpec(
        instances=(Instance("PointProducer", {}),),
        externals={"books": Buffer("BBO", 4)},
        buffers={POINTS: Buffer("Point2D", 2), PRICES: Buffer("F64", 4)},
        aliases={VIEW: Ref(POINT, fields=("x",)), POINT: Ref(POINTS, 1)},
        calls={COMPUTE: Method(0, "compute"), COPY: copy},
        events={},
        outputs={"prices": Ref(PRICES), "x": Ref(VIEW)},
        entries={"all": Entry(plan, ("books",))},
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
        instances=(Instance("Interleaved", {"input": Ref(PRICES, 0)}),),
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
    final, save = OutputRef(11, "final"), NodeId(31)
    plan = spec.entries["all"].plan
    plan = replace(
        plan, root=(*plan.root, NodeItem(save)), node_types={**plan.node_types, save: PlainNode()}
    )
    spec = replace(
        spec,
        calls={**spec.calls, save: Copy(Ref(PRICES, 3), Ref(final, 0))},
        buffers={**spec.buffers, final: Buffer("F64", 1)},
        entries={"all": Entry(plan, ("books",))},
        init_copies={1: (COPY, save)},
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
    check_board(REGISTRY, replace(spec, calls={COMPUTE: Method(0, "compute"),
                                               COPY: replace(copy, source_stride=2)}))


def test_init_can_read_a_copied_buffer_but_not_a_later_instance() -> None:
    init = MethodSpec("init", "init", True, None, (PortSpec("seed", "read", "scalar", "F64"),))
    seed = replace(REGISTRY.nodes[0], name="Seed", methods=(init,))
    registry = replace(REGISTRY, nodes=(*REGISTRY.nodes, seed))
    spec = _copy_board()
    constant = Instance("Constant", {})
    spec = replace(
        spec, instances=(*spec.instances, Instance("Seed", {"seed": Ref(PRICES, 3)}), constant)
    )
    board = check_board(registry, spec)
    assert board.type_of(spec.instances[1].reads["seed"]) == "F64"
    with pytest.raises(ValueError, match="init of instance 1 .*copy at boundary 2"):
        check_board(registry, replace(spec, init_copies={2: (COPY,)}))
    later = Instance("Seed", {"seed": Ref(OutputRef(2, "output"))})
    with pytest.raises(ValueError, match="before construction"):
        check_board(registry, replace(spec, instances=(spec.instances[0], later, constant)))

    point = OutputRef(1, "point")
    early = Instance("Seed", {"seed": Ref(point, fields=("x",))})
    with pytest.raises(ValueError, match="init of instance 0 .*before construction"):
        check_board(registry, replace(
            spec,
            instances=(early, spec.instances[0]),
            aliases={point: Ref(POINTS, 1)},
            calls={COMPUTE: Method(1, "compute"), COPY: STRIDED},
            outputs={"prices": Ref(PRICES)},
        ))
