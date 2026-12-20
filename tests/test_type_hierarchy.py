"""Tests for open-set covariant External < Event < Value hierarchy, structs, and Graph API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, assert_type

import pytest

from tapeout import (
    Event,
    EventEdge,
    EventRef,
    External,
    ExternalEdge,
    ExternalRef,
    Graph,
    NodeCall,
    NodeOutputs,
    Scalar,
    Tensor,
    Tensor1D,
    Tensor2D,
    Value,
    output_scalar,
)
from tapeout.ir.refs import data_of
from tests._sample_types import OrderBookLevel, Price, Tick


@dataclass(frozen=True)
class Quote:
    """Real user dataclass expecting plain Price (must accept externals, events, and outputs)."""

    bid: Price
    ask: Price


def test_open_set_covariant_link_subtyping_and_real_user_ergonomics() -> None:
    g = Graph()

    # Arbitrary user-defined types get exact External typing with ZERO hardcoded core types!
    bid = g.add_external("bid", Price)
    ask = g.add_external("ask", Price)
    tick = g.add_external("tick", Tick)

    assert_type(bid, Price[External])
    assert_type(tick, Tick[External])
    assert isinstance(bid, Price)
    assert bid.is_external and bid.is_event

    # Real-user pattern #1: pass externals straight into Quote(bid: Price, ask: Price)
    q = Quote(bid=bid, ask=ask)
    assert isinstance(q.bid, Price)

    # Real-user pattern #2: event-requiring port accepts Event AND External, rejects plain Value
    def on_price(ev: Price[Event]) -> Price:
        ref = ev.ref
        assert isinstance(ref, EventRef)
        nid = ev.graph.add_node(NodeCall(definition="Observe", events=(("x", ref),)))
        return output_scalar(ev.graph, nid, "out", Price)

    observed = on_price(bid)
    assert_type(observed, Price[Value])
    assert not observed.is_event and not observed.is_external

    # trigger_like promotes plain Price -> Price[Event] (accepted by on_price, rejected by group)
    re_triggered = observed.trigger_like(tick)
    assert_type(re_triggered, Price[Event])
    assert re_triggered.is_event and not re_triggered.is_external
    _ = on_price(re_triggered)

    # Real-user pattern #3: add_trigger_group statically & dynamically requires External handles
    def register_group(graph: Graph, exts: list[ExternalEdge]) -> None:
        graph.add_trigger_group("quotes", exts)

    register_group(g, [bid, ask, tick])
    assert g.trigger_groups == {"quotes": ("bid", "ask", "tick")}

    with pytest.raises(TypeError, match="requires external handles"):
        g.add_trigger_group("bad", [re_triggered])  # type: ignore[list-item]

    # Real-user pattern #4: mixed list [Price[External], Price[Value]] infers list[Price] cleanly
    xs = [bid, observed]
    vec = Tensor.from_1d(xs)
    assert_type(vec, Tensor1D[Price[Value], Value])
    assert vec.shape == (2,)


def test_only_original_externals_can_declare_groups() -> None:
    g = Graph()
    x = g.add_external("x", Price).tag("original")
    clock = g.add_external("clock", Tick)
    m = g.add_external_tensor("m", Price, (2, 3))
    g.add_trigger_group("inputs", [x, m])

    def copy_external(edge: ExternalEdge) -> EventEdge:
        return edge.split()

    def copy_scalar(scalar: Scalar[External]) -> Scalar[Event]:
        return scalar.split()

    assert copy_scalar(x).trigger_like(clock).ref == x.trigger_like(clock).ref
    assert copy_external(m).ref == m.ref
    alias = x.split().tag("copy")
    assert_type(alias, Price[Event])
    assert x.get_tags() == {"original"} and alias.get_tags() == {"copy"}
    pair = EventRef(ExternalRef("x"), ExternalRef("x"))
    for event in (alias, x.trigger_like(x), Price(pair, g)):
        assert event.is_event and not event.is_external
        assert event.ref == pair
        assert clock.trigger_like(event).ref == EventRef(ExternalRef("x"), ExternalRef("clock"))
        with pytest.raises(TypeError, match="requires external handles"):
            g.add_trigger_group("bad", [event])  # type: ignore[list-item]

    plain = m.T.T
    sampled = plain.trigger_like(x).trigger_like(clock)
    assert m.spec == sampled.spec == plain.spec
    assert m.spec.ref == ExternalRef("m")
    assert sampled.ref == EventRef(ExternalRef("clock"), ExternalRef("m"))
    for view in (plain, m.reshape(2, 3), plain.split()):
        assert not view.is_event and not view.is_external
        with pytest.raises(TypeError, match="requires an event or external"):
            x.trigger_like(view)  # type: ignore[arg-type]
    for member in (plain, m.split(), m.trigger_like(m), sampled):
        with pytest.raises(TypeError, match="requires external handles"):
            g.add_trigger_group("bad", [member])  # type: ignore[list-item]

    g.add_output("original", m)
    assert g.output_name_for(plain) is None and g.output_name_for(sampled) is None
    g.add_output("plain", plain)
    g.add_output("sampled", sampled)
    assert g.output_name_for(m) == "original"
    assert g.output_name_for(plain) == "plain"
    assert g.output_name_for(sampled) == "sampled"


def test_struct_field_access_and_external_tensor_over_arbitrary_user_types() -> None:
    with Graph() as g:
        lvl = g.add_external("lvl", OrderBookLevel)
        assert_type(lvl, OrderBookLevel[External])
        bid = lvl.bid
        assert_type(bid, Price[Value])
        assert isinstance(bid, Price)
        assert lvl.trigger_like(g.add_external("tick", Tick)).bid.ref == bid.ref
        assert not bid.is_event

        # Open-set external tensors work over ANY user-defined scalar or struct type!
        m = g.add_external_tensor("m", Price, (3, 2))
        assert_type(m, Tensor2D[Price[Value], External])
        assert_type(m[0, 1], Price[Value])
        assert m.shape == (3, 2)
        assert m.T.shape == (2, 3)
        assert m.view[:, 0].shape == (3,)
        assert m.reshape((6,)).shape == (6,)

        levels = g.add_external_tensor("levels", OrderBookLevel, (5,))
        assert_type(levels, Tensor1D[OrderBookLevel[Value], External])
        assert_type(levels[0].bid, Price[Value])

        rate = Price.external("rate")
        assert_type(rate, Price[External])
        assert rate.graph is g
        g.add_trigger_group("all", [lvl, m, levels, rate])


def test_node_outputs_caching_unique_names_and_hierarchical_namespaces() -> None:
    g = Graph()
    x = g.add_external("x", Price)

    class SplitOutputs(NodeOutputs):
        @property
        def lo(self) -> Price:
            return self._cached_scalar("lo", Price)

        @property
        def hi(self) -> Price[Event]:
            return self._cached_event_scalar("hi", Price)

    with g.namespace("signal_q"), g.namespace("market_a"):
        nid = g.add_node(NodeCall(definition="Split", inputs=(("x", data_of(x.ref)),)))
        out = SplitOutputs(g, nid).tag("book").unique_name("split_main")

    assert out.get_tags() == frozenset({"signal_q", "signal_q/market_a", "book"})
    assert out.has_unique_name("split_main")
    assert g.get_by_unique_name("split_main", SplitOutputs) is out

    assert out.lo is out.lo
    assert out.lo.has_tag("book")
    assert_type(out.hi, Price[Event])
    assert out.hi.is_event and not out.hi.is_external

    decl = g.add_output("split_lo", out.lo)
    assert decl.name == "split_lo"
    assert g.output_name_for(out.lo) == "split_lo"
    assert g.output_name_for(out.hi) is None

    with pytest.raises(TypeError, match="no truth value"):
        bool(out)
    with pytest.raises(TypeError, match="no truth value"):
        bool(out.lo)


def test_ambient_graph_cross_graph_isolation() -> None:
    g1 = Graph()
    g2 = Graph()
    x1 = g1.add_external("x", Price)
    x2 = g2.add_external("x", Price)

    with g1:
        with pytest.raises(ValueError, match="ambient"):
            x2.trigger_like(x1)
        with pytest.raises(ValueError, match="different Graph"):
            g1.add_output("bad", x2)
        with pytest.raises(ValueError, match="different Graph"):
            g1.add_trigger_group("bad", [x2])

    nid = g1.add_node(NodeCall(definition="Id", inputs=(("x", data_of(x1.ref)),)))
    plain = output_scalar(g1, nid, "out", Price)
    bad_ev: Any = plain
    with pytest.raises(TypeError, match="requires an event or external"):
        plain.trigger_like(bad_ev)
