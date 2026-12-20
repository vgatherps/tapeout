"""End-to-end vertical-slice smoke tests: codegen -> Python Graph -> compile_board -> run.

NOTE / TODO: Invoking ``compile_cpp`` (``clang++``) directly from Python tests here is a
temporary smoke-test hack. Do not duplicate inline C++ compilation across Python unit tests —
once the proper compile-to-server-``dlopen`` workflow lands, replace these ad-hoc C++ test
compilations with that path and keep Python tests focused on IR/lowering/``BoardSpec`` checks.
"""

from __future__ import annotations

import json
from pathlib import Path

from tapeout.compile import compile_board, export_params_json, lower_board
from tapeout.ir.graph import Graph
from tapeout.ir.nodes import (
    ExternalDecl,
    FieldAccess,
    NodeCall,
    OutputDecl,
    TensorGather,
    TensorIndex,
    TensorSpec,
)
from tapeout.ir.refs import EventRef, ExternalRef, OutputRef
from tapeout.prep import DecodedParamStruct, GraphSnapshot, load_graph_json
from tapeout.registry import RegistrySpec, StructuralScalar, load_registry_schema
from tests.emit import REGISTRY_PATH, compile_cpp
from tests.prep.builders import import_generated_basic_module


def _registry_with_constant_f64() -> RegistrySpec:
    base_registry = load_registry_schema(REGISTRY_PATH)
    const_node = load_registry_schema(
        {
            "schema_version": 2,
            "types": [{"name": "F64", "cpp_type": "double", "kind": "builtin"}],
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
                }
            ],
        }
    ).nodes[0]
    return base_registry.model_copy(update={"nodes": (*base_registry.nodes, const_node)})


def test_end_to_end_generated_dsl_to_compiled_board_live_and_wire(tmp_path: Path) -> None:
    """Full vertical slice: basic_registry -> codegen -> Graph DSL -> compile_board -> clang++."""
    m = import_generated_basic_module(tmp_path, "_tapeout_e2e_basic")
    registry = load_registry_schema(REGISTRY_PATH)

    with Graph() as g:
        px = m.F64.external("px")
        tick = m.Unit.external("tick")
        reset = m.F64.external("reset")

        # Eliminated nodes: non-param Add and param-owning Constant with unique_name!
        _dead_add = m.Add(a=px, b=px).unique_name("dead_add")
        _dead_const = m.Constant(m.ConstantInit(value=999.0)).unique_name("dead_limit")

        limit = m.Constant(m.ConstantInit(value=10.0)).unique_name("limit")
        cnt = m.Counter(trigger=tick, new_value=reset, initial=8.0).unique_name("counter")
        total = m.Add(a=cnt, b=px).unique_name("total")
        alert = m.ThresholdAlert(threshold=limit, value=total)
        logged = m.EventLogger(alert.alert)

        g.add_output("count", cnt)
        g.add_output("total", total)
        g.add_output("logged", logged)
        g.add_output("alert_val", alert.alert)
        g.add_trigger_group("ticks_only", [tick])
        g.add_trigger_group("px_only", [px])

    wire_snap = load_graph_json(g.to_json())
    live_spec = lower_board(g, registry)
    wire_spec = lower_board(wire_snap, registry)
    assert live_spec == wire_spec
    assert live_spec.unique_names == {
        "dead_limit": _dead_const.ref.node_id,
        "limit": limit.ref.node_id,
        "counter": cnt.ref.node_id,
    }
    assert live_spec.dead_params == frozenset({_dead_const.ref.node_id})

    bundle = compile_board(g, registry, name="signal_board", shared=False, chunks_per_tu=2)
    params_json = export_params_json(g)

    # Also test overriding via unique_name (including eliminated "dead_limit")!
    named_params = json.dumps(
        [
            {"unique_name": "limit", "value": {"value": 10.0}},
            {"unique_name": "counter", "value": 8.0},
            {"unique_name": "dead_limit", "value": {"value": 12345.0}},
        ]
    )

    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include <cmath>
        int main() {{
            const auto& d = lookup("signal_board");
            for (std::string_view cfg : {{std::string_view({json.dumps(params_json)}),
                                         std::string_view({json.dumps(named_params)})}}) {{
                Host host(d, cfg);
                // Init: counter = 8.0, px = NaN -> total = NaN, alert not fired.
                assert(value(host.output("count")) == 8.0);
                assert(std::isnan(value(host.output("total"))));
                assert(host.output("alert_val").fired != nullptr);
                assert(!*host.output("alert_val").fired);

                // Tick only: counter = 9.0, px still NaN -> no alert.
                tapeout_mark(host.input("tick"));
                host.run("ticks_only");
                assert(value(host.output("count")) == 9.0);
                assert(!*host.output("alert_val").fired);

                // Set px = 2.0 and fire px_only: total = 9 + 2 = 11 > 10 -> alert fires & logs 11!
                *static_cast<double*>(host.input("px").data) = 2.0;
                tapeout_mark(host.input("px"));
                host.run("px_only");
                assert(value(host.output("total")) == 11.0);
                assert(*host.output("alert_val").fired);
                assert(value(host.output("logged")) == 11.0);

                // Reset counter to 1.0 via "all": total = 1 + 2 = 3 <= 10 -> alert does not fire,
                // logged retains 11.0.
                *static_cast<double*>(host.input("reset").data) = 1.0;
                tapeout_mark(host.input("reset"));
                host.run("all");
                assert(value(host.output("count")) == 1.0);
                assert(value(host.output("total")) == 3.0);
                assert(!*host.output("alert_val").fired);
                assert(value(host.output("logged")) == 11.0);
            }}
        }}
        """,
        signal_board=bundle,
    )


def test_end_to_end_field_access_tensor_index_and_gather_buffer(tmp_path: Path) -> None:
    """FieldAccess chains, tensor externals, TensorIndex, and in-place + copy TensorGather."""
    registry = _registry_with_constant_f64()

    g = Graph()
    g.declare_tensor_external("books", "BBO", (2,))
    g.declare_scalar_external("bias", "F64")

    # books[1].bid.price via TensorIndex -> FieldAccess -> FieldAccess
    book1 = g.add_node(
        TensorIndex(
            source=TensorSpec(ExternalRef("books"), (2,)), indices=(1,), element_type="BBO"
        )
    )
    bid1 = g.add_node(
        FieldAccess(source=OutputRef(book1, "element"), field_name="bid", field_type="Level")
    )
    bid_px = g.add_node(
        FieldAccess(source=OutputRef(bid1, "field"), field_name="price", field_type="F64")
    )
    summed = g.add_node(
        NodeCall(
            definition="Add",
            inputs=(("a", OutputRef(bid_px, "field")), ("b", ExternalRef("bias"))),
        )
    )
    from tapeout.registry.structural import StructuralScalar

    fixed_id = g.add_node(
        NodeCall(
            definition="ConstantF64",
            nttp_args=(("value", StructuralScalar("f64", 2.5)),),
        )
    )
    g.register_unique_name(fixed_id, "literal")
    fixed_ref = OutputRef(fixed_id, "output")
    g.add_output_ref("fixed", fixed_ref, type_name="F64")
    gathered = g.add_node(
        TensorGather(
            sources=(
                OutputRef(summed, "output"), ExternalRef("bias"), OutputRef(bid_px, "field"),
                fixed_ref, OutputRef(summed, "output"),
            ),
            shape=(5,),
            element_type="F64",
        )
    )
    g.add_output_ref("vec", OutputRef(gathered, "value"), type_name="F64", shape=(5,))
    g.add_output_ref("bid_px", OutputRef(bid_px, "field"), type_name="F64")

    spec = lower_board(g, registry)
    assert OutputRef(summed, "output") in spec.in_place
    assert fixed_ref not in spec.in_place
    assert not spec.unique_names
    assert spec == lower_board(load_graph_json(g.to_json()), registry)

    bundle = compile_board(g, registry, name="gather_board", shared=False)
    compile_cpp(
        tmp_path,
        """
        #include <host.hpp>
        #include <nodes/structs.hpp>
        int main() {
            Host host(lookup("gather_board"));
            assert(value(host.output("fixed")) == 2.5);
            const auto* vec = static_cast<const double*>(host.output("vec").data);
            assert(vec[3] == 2.5);
            auto* books = static_cast<tapeout_test::BBO*>(host.input("books").data);
            books[1].bid.price = 100.25;
            books[1].bid.size = 5.0;
            tapeout_mark(host.input("books"));
            *static_cast<double*>(host.input("bias").data) = 0.75;
            tapeout_mark(host.input("bias"));
            host.run("all");

            assert(vec[0] == 101.0);
            assert(vec[1] == 0.75);
            assert(vec[2] == 100.25);
            assert(vec[3] == 2.5);
            assert(value(host.output("bid_px")) == 100.25);
            assert(vec[4] == 101.0);

            *static_cast<double*>(host.input("bias").data) = 1.75;
            tapeout_mark(host.input("bias"));
            host.run("all");
            assert(vec[0] == 102.0);
            assert(vec[4] == 102.0);
        }
        """,
        gather_board=bundle,
    )


def test_end_to_end_out_of_order_wire_snapshot_and_shared_dso(tmp_path: Path) -> None:
    """Out-of-order wire GraphSnapshot compiles to a shared library and loads via dlopen."""
    registry = _registry_with_constant_f64()

    x, clk, other = ExternalRef("x"), ExternalRef("clk"), ExternalRef("other")
    pulse = OutputRef(7, "pulse")
    clocked = OutputRef(13, "pulse")
    snap = GraphSnapshot(
        externals=(
            ExternalDecl("x", "F64"), ExternalDecl("clk", "Unit"), ExternalDecl("other", "F64")
        ),
        nodes={
            0: NodeCall(
                definition="Add",
                inputs=(("a", OutputRef(1, "output")), ("b", ExternalRef("x"))),
            ),
            1: NodeCall(
                definition="Constant",
                params=DecodedParamStruct((("value", 5.5),)),
            ),
            # The outer gather has the lower ID, but must read the inner copy after it runs.
            2: TensorGather((OutputRef(3, "element"),), (1,), "F64"),
            3: TensorIndex(TensorSpec(OutputRef(4, "value"), (2,)), (0,), "F64"),
            4: TensorGather((x, EventRef(clk, x)), (2,), "F64"),
            5: TensorGather((x, other), (2,), "F64"),
            6: TensorIndex(TensorSpec(OutputRef(5, "value"), (2,)), (0,), "F64"),
            7: NodeCall("Pulse", inputs=(("input", OutputRef(6, "element")),)),
            8: TensorGather((EventRef(clk, OutputRef(9, "element")),), (1,), "F64"),
            9: TensorIndex(TensorSpec(OutputRef(10, "value"), (1,)), (0,), "F64"),
            10: TensorGather((OutputRef(11, "output"),), (1,), "F64"),
            11: NodeCall("ConstantF64", nttp_args=(("value", StructuralScalar("f64", 1.0)),)),
            12: TensorIndex(TensorSpec(OutputRef(8, "value"), (1,)), (0,), "F64"),
            13: NodeCall("Pulse", inputs=(("input", OutputRef(12, "element")),)),
        },
        tags={nid: frozenset() for nid in range(14)},
        unique_names={1: ("offset",)},
        outputs=(
            OutputDecl("y", OutputRef(0, "output"), "F64"),
            OutputDecl("nested", OutputRef(2, "value"), "F64", (1,)),
            OutputDecl("positive", EventRef(pulse, pulse), "Unit"),
            OutputDecl("clocked", EventRef(clocked, clocked), "Unit"),
        ),
        trigger_groups=(("other_only", ("other",)),),
    )

    bundle = compile_board(snap, registry, name="dso_board", shared=True)
    params_json = export_params_json(snap)

    compile_cpp(
        tmp_path,
        f"""
        #include <host.hpp>
        #include <dlfcn.h>
        int main(int argc, char** argv) {{
            assert(argc == 2);
            void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
            assert(handle != nullptr);
            auto* desc = static_cast<const tapeout_descriptor*>(dlsym(handle, "tapeout_board_v1"));
            assert(desc != nullptr);
            {{
                Host host(*desc, {json.dumps(params_json)});
                *static_cast<double*>(host.input("x").data) = 4.5;
                tapeout_mark(host.input("x"));
                host.run("all");
                assert(value(host.output("y")) == 10.0);
                assert(value(host.output("nested")) == 4.5);
                assert(*host.output("positive").fired);
                assert(!*host.output("clocked").fired);

                *static_cast<double*>(host.input("other").data) = 7.0;
                tapeout_mark(host.input("other"));
                host.run("other_only");
                assert(!*host.output("positive").fired);

                tapeout_mark(host.input("clk"));
                host.run("all");
                assert(*host.output("clocked").fired);
            }}
            assert(dlclose(handle) == 0);
        }}
        """,
        shared=True,
        dso_board=bundle,
    )
