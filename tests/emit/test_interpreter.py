"""Exercise a prebuilt node library through the same stdio protocol as compiled boards."""

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

from tapeout import Graph
from tapeout.compile import compile_board, export_params_json, plan_board
from tapeout.ir import EventRef, ExternalRef, NodeCall, OutputRef
from tapeout.ir.nodes import DecodedParamStruct
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tests.emit import dump_registry
from tests.emit._generated import generate_and_load
from tests.emit.server import (
    Server,
    build_interpreter,
    build_server,
    interpreted_server,
)
from tests.emit.test_structural_constants_emit import _CUSTOM_HEADER

_HEADER = _CUSTOM_HEADER + """\
#include <nodes/structs.hpp>
template <std::size_t N> struct Sum {
    static void compute(tapeout::In<struct_test::Vec<N>, "v"> v, tapeout::Out<double, "out"> out) {
        double sum = 0;
        for (double element : (*v).data) sum += element;
        out.set(sum);
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, Sum, compute)>;
};
TAPEOUT_TEMPLATE(Sum, "custom_structural.hpp", tapeout::Nttp<std::size_t, "n">);
struct ReadLevel {
    static void compute(tapeout::In<struct_test::ImmovableVal, "x"> x,
                        tapeout::Out<tapeout_test::Level, "out"> out) {
        out.set({static_cast<double>(x.valid_ref()->tag), x.valid_ref()->x});
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(compute, ReadLevel, compute)>;
};
TAPEOUT_TYPE(ReadLevel, "custom_structural.hpp");
struct CleanupOrder {
    static inline int next = 0;
    int previous = 0;
    void on_tick(tapeout::EventIn<tapeout::Unit, "tick">, tapeout::Out<double, "out"> out) {
        out.set(previous);
    }
    void cleanup() noexcept { previous = ++next; }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(event, CleanupOrder, on_tick),
                                             TAPEOUT_METHOD(cleanup, CleanupOrder, cleanup)>;
};
TAPEOUT_TYPE(CleanupOrder, "custom_structural.hpp");
"""

_REGISTRATION = """\
#include "custom_structural.hpp"
#include <nodes/basic.cpp>
#include <nodes/mapped.hpp>
#include <nodes/cleanup.hpp>
#include <nodes/lists.cpp>
tapeout::RegisterFamily<tapeout_test::SampleSum> samples{};
tapeout::RegisterInstance<tapeout_test::SampleSum<3>> three{};
tapeout::RegisterFamily<struct_test::ConstantPoint> points{};
tapeout::RegisterFamily<struct_test::TemplateFilter> filters{};
tapeout::RegisterInstance<struct_test::TemplateFilter<struct_test::SizeCfg{5}>> five{};
tapeout::RegisterFamily<struct_test::ConstImmovable> family{};
tapeout::RegisterInstance<struct_test::ConstImmovable<11.0, 1>> immovable{};
tapeout::RegisterFamily<struct_test::FillVec> fill{};
tapeout::RegisterInstance<struct_test::FillVec<3>> fill3{};
tapeout::RegisterFamily<Sum> sums{};
tapeout::RegisterInstance<Sum<3>> sum3{};
tapeout::Register<ReadLevel> read_level{};
tapeout::Register<CleanupOrder> order{};
tapeout::Register<tapeout_test::MidPrice> mid{};
tapeout::Register<tapeout_test::ListSum> sum{};
tapeout::Register<tapeout_test::TickVolume> volume{};
tapeout::Register<tapeout_test::ScratchCount> scratch{};
tapeout::Register<tapeout_test::CleanupCount> cleanups{};
tapeout::RegisterFamily<tapeout::ConstantF64> literal{};
"""


@dataclass(frozen=True)
class Library:
    plugin: Path
    raw: str
    registry: RegistrySpec
    module: ModuleType

    def plan(self, root: Path, g: Graph, registry: RegistrySpec | None = None, *,
             server: Server | None = None) -> Server:
        path = root / "plan.json"
        path.write_text(plan_board(g, registry or self.registry))
        return interpreted_server(self.plugin, path, server=server)


@pytest.fixture(scope="session")
def library(tmp_path_factory: pytest.TempPathFactory) -> Library:
    root = tmp_path_factory.mktemp("interpreter")
    (root / "custom_structural.hpp").write_text(_HEADER)
    raw = dump_registry(root, _REGISTRATION + """\
#include <iostream>
int main() { return tapeout::dump_registry(std::cout, std::cerr); }
""").read_text()
    registry = load_registry_schema(json.loads(raw))
    return Library(build_interpreter(root, _REGISTRATION), raw, registry,
                   generate_and_load(root, registry))


def test_parameters_and_init_propagation_reach_outputs(tmp_path: Path, library: Library) -> None:
    raw = json.loads(library.raw)
    constant = next(n for n in raw["nodes"] if n["name"] == "Constant")
    constant["params"]["cpp_header"] = "moved.hpp"
    registry = load_registry_schema(raw)
    m = library.module
    with Graph() as g:
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")
        count = m.Counter(trigger=tick, new_value=reset, initial=1).unique_name("counter")
        bias = m.Constant(m.ConstantInit(value=2.0)).unique_name("bias")
        g.add_output("count", count)
        g.add_output("total", m.Add(a=count, b=bias))
    params = ('[{"unique_name":"bias","value":{"value":2}},'
              '{"unique_name":"counter","value":13}]')
    with library.plan(tmp_path, g, registry).start(params) as board:
        assert board.get("count") == 13
        assert board.get("total") == 15


def test_templated_value_between_nodes(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        g.add_output("sum", m.Sum(v=m.FillVec(x=x, n=3)))
    with library.plan(tmp_path, g).start() as board:
        board.set(x=2)
        board.call()
        assert board.get("sum") == 12


def test_external_only_needs_no_template_instance(tmp_path: Path, library: Library) -> None:
    g = Graph()
    g.declare_scalar_external("input", "Point2D")
    g.add_output_ref("point", ExternalRef("input"), type_name="Point2D")
    with library.plan(tmp_path, g).start():
        pass


def test_template_struct_with_same_fields_is_not_interchangeable(
    tmp_path: Path, library: Library,
) -> None:
    raw = json.loads(library.raw)
    node = next(n for n in raw["nodes"] if n["name"] == "TemplateFilter")
    node["nttp_params"][0]["cpp_type"] = "other::SizeCfg"
    registry = load_registry_schema(raw)
    m = generate_and_load(tmp_path, registry)
    with Graph() as g:
        g.add_output("out", m.TemplateFilter(x=m.F64.external("x"), cfg=m.SizeCfg(window=5)))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(
        tmp_path, g, registry,
    ).start():
        pass
    assert "TemplateFilter" in failure.value.stderr
    assert "/nttp_params/0/cpp_type" in failure.value.stderr


def test_unregistered_instance_names_node_and_value(tmp_path: Path, library: Library) -> None:
    g = Graph()
    g.declare_scalar_external("x", "F64")
    x = ExternalRef("x")
    sample = g.add_node(NodeCall(
        "SampleSum", nttp_args=(("scale", StructuralScalar("u64", 2)),),
        inputs=(("x", x),), events=(("tick", EventRef(x, x)),),
    ))
    g.add_output_ref("sum", OutputRef(sample, "total"), type_name="F64")
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(tmp_path, g).start(
        export_params_json(g)
    ):
        pass
    assert f"node {sample}: tapeout_test::SampleSum with scale=2" in failure.value.stderr
    assert "add tapeout::RegisterInstance<tapeout_test::SampleSum<2>>" in failure.value.stderr


def test_many_trigger_groups(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        y = m.F64.external("y")
        g.add_output("out", m.Add(a=x, b=y))
        for i in range(300):
            g.add_trigger_group(f"group{i}", [x])
    with library.plan(tmp_path, g).start() as board:
        board.set(y=7)
        for i in range(300):
            board.set(x=i)
            board.call(f"group{i}")
            assert board.get("out") == i + 7


def test_interpreter_matches_compiled_board(tmp_path: Path, library: Library) -> None:
    (tmp_path / "custom_structural.hpp").write_text(_HEADER)
    m = library.module
    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")
        count = m.Counter(trigger=tick, new_value=reset, initial=1).unique_name("counter")
        total = m.Add(a=px, b=count)
        limit = m.Constant(m.ConstantInit(value=8.0)).unique_name("limit")
        g.add_output("sum", m.Add(a=count, b=limit))
        g.add_output("constant", m.ReadLevel(x=m.ConstImmovable(x=11.0, tag=1)).size)
        alert = m.ThresholdAlert(threshold=limit, value=total).alert
        g.add_output("logged", m.EventLogger(alert))
        g.add_output("alert", alert)
        g.add_output("count", count)
        pulse = m.Pulse(px)
        g.add_output("pulse", pulse)
        g.add_output("pulse_order", m.CleanupOrder(tick=pulse))
        g.add_output("tick_order", m.CleanupOrder(tick=tick))
        g.add_trigger_group("price", [px])

    commands: list[Mapping[str, object]] = [
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_output", "name": "sum"},
        {"cmd": "get_output", "name": "constant"},
        {"cmd": "set_external", "name": "reset", "value": 5},
        {"cmd": "set_external", "name": "px", "value": 9},
        {"cmd": "call_group_main_only", "name": "price"},
        {"cmd": "get_event", "name": "pulse"},
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "call_cleanup"},
        {"cmd": "get_event", "name": "pulse"},
        # The price group didn't consume the pending reset.
        {"cmd": "call_main_only"},
        {"cmd": "get_output", "name": "count"},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "set_external", "name": "px", "value": -6},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "call_group", "name": "price"},
        {"cmd": "get_event", "name": "alert"},
        {"cmd": "get_output", "name": "logged"},
        {"cmd": "set_external", "name": "tick", "value": None},
        {"cmd": "call_main_only"},
        {"cmd": "call"},
        {"cmd": "get_output", "name": "count"},
        *(
            command
            for _ in range(2)
            for command in (
                {"cmd": "set_external", "name": "tick", "value": None},
                {"cmd": "set_external", "name": "px", "value": 1},
                {"cmd": "call"},
            )
        ),
        {"cmd": "get_output", "name": "pulse_order"},
        {"cmd": "get_output", "name": "tick_order"},
    ]
    server = build_server(tmp_path, compile_board(g, library.registry))
    params = ('[{"unique_name":"limit","value":{"value":10}},'
              '{"unique_name":"counter","value":13}]')
    expected = server.exchange(commands, params)
    assert all(reply["status"] == "ok" for reply in expected)
    assert [reply["data"] for reply in expected[:3]] == [13, 23, 11]
    interpreter = library.plan(tmp_path, g, server=server)
    assert interpreter.exchange(commands, params) == expected

    # A stale field type must fail even if the supplied value would fit both types.
    raw = json.loads(library.raw)
    constant = next(node for node in raw["nodes"] if node["name"] == "Constant")
    constant["params"]["fields"][0].update(type="f32", cpp_type="float")
    stale = Graph()
    node = stale.add_node(NodeCall("Constant", params=DecodedParamStruct((("value", 10.0),))))
    stale.add_output_ref("limit", OutputRef(node, "output"), type_name="F64")
    interpreter = library.plan(tmp_path, stale, load_registry_schema(raw))
    with (
        pytest.raises(subprocess.CalledProcessError) as failure,
        interpreter.start(export_params_json(stale)),
    ):
        pass
    assert "Constant differs at /params/fields/0/" in failure.value.stderr


def test_projected_type_in_another_namespace(tmp_path: Path, library: Library) -> None:
    raw = json.loads(library.raw)
    level = next(t for t in raw["types"] if t["name"] == "Level")
    level["cpp_type"] = "other::Level"
    registry = load_registry_schema(raw)
    m = generate_and_load(tmp_path, registry)
    with Graph() as g:
        g.add_output("bid", m.BBO.external("book").bid)
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(
        tmp_path, g, registry,
    ).start():
        pass
    assert "Level differs at /cpp_type" in failure.value.stderr


def test_cleanup_only_once_per_active_node(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x, y, z = (m.F64.external(name) for name in "xyz")
        g.add_output("active", m.CleanupCount(buy=x, sell=y))
        g.add_output("idle", m.CleanupCount(buy=z, sell=x))
        g.add_trigger_group("y", [y])
    with library.plan(tmp_path, g).start() as board:
        board.set(x=1, y=1)
        board.call("y")
        board.set(y=2)
        board.call()
        assert board.get("active") == 1
        assert board.get("idle") == 0
        board.set(x=2)
        board.call()
        assert board.get("active") == 2
        assert board.get("idle") == 1


def test_scratch_preserves_overlapping_values(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        x = m.F64.external("x")
        y = m.F64.external("y")
        a = m.Add(a=x, b=y)
        b = m.Add(a=a, b=y)
        g.add_output("total", m.Add(a=a, b=b))
        g.add_trigger_group("price", [x], slow=True)
    with library.plan(tmp_path, g).start() as board:
        board.set(x=3, y=7)
        board.call("price")
        assert board.get("total") == 27
        board.set(y=2)
        board.call()
        assert board.get("total") == 12


def test_wrong_parameter_type(tmp_path: Path, library: Library) -> None:
    m = library.module
    with Graph() as g:
        g.add_output("out", m.Constant(m.ConstantInit(value=1.0)).unique_name("bias"))
    with pytest.raises(subprocess.CalledProcessError) as failure, library.plan(tmp_path, g).start(
        '[{"unique_name":"bias","value":{"value":true}}]'
    ):
        pass
    assert "bias.value" in failure.value.stderr


def test_unsupported_list_port(library: Library) -> None:
    m = library.module
    with Graph() as g:
        g.add_output("total", m.ListSum([m.F64.external("x")]))
    with pytest.raises(ValueError, match="ListSum.*lists"):
        plan_board(g, library.registry)
