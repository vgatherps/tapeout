"""Exercise the stdio server with generated shared boards."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from tapeout.emit import BoardSpec, Buffer, Entry, Instance, Ref, emit_board
from tapeout.ir.refs import ExternalRef, OutputRef
from tapeout.registry import ValueType, build_value_type, load_registry_schema
from tapeout.sort import ExecutionGraph
from tests.emit import REGISTRY_PATH, dump_registry, plan
from tests.emit.server import Board, BoardError, Server, build_server
from tests.emit.test_structural_constants_emit import _CUSTOM_HEADER


@pytest.fixture(scope="module")
def builtin_server(tmp_path_factory: pytest.TempPathFactory) -> tuple[Server, Path]:
    tmp_path = tmp_path_factory.mktemp("builtin_server")
    registry = load_registry_schema(REGISTRY_PATH)
    f32 = registry.type_map()["F64"].model_copy(update={"name": "F32", "cpp_type": "float"})
    registry = registry.model_copy(update={"types": (*registry.types, f32)})
    empty = plan(ExecutionGraph())
    externals: dict[str, str | Buffer] = {"x": "F32", "y": "F64", "buf": Buffer("F64", 3)}
    pulses = {f"{name}_pulse": ExternalRef(name) for name in externals}
    spec = BoardSpec(
        instances={}, externals=externals, buffers={}, calls={}, events={},
        outputs={
            "x": Ref(ExternalRef("x")), "y": Ref(ExternalRef("y")),
            **{name: Ref(source) for name, source in pulses.items()},
        },
        output_events=pulses,
        entries={"all": Entry(empty, tuple(externals))}, propagation=empty,
    )
    return build_server(tmp_path, emit_board(registry, spec, shared=True)), tmp_path


def test_builtin_server(builtin_server: tuple[Server, Path]) -> None:
    run, tmp_path = builtin_server
    with pytest.raises(subprocess.CalledProcessError) as failure:
        run.exchange([], params="{}")
    assert "expected parameter array" in failure.value.stderr

    args = list(run.args)
    bad_file = subprocess.run(
        [*args, tmp_path], input="", capture_output=True, encoding="utf-8", timeout=10
    )
    assert bad_file.returncode == 1 and "parameter file" in bad_file.stderr
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as closed_pipe:
        failed_write = subprocess.run(
            args, input='{"cmd":"call"}\n', stdout=closed_pipe, stderr=subprocess.PIPE,
            restore_signals=False, encoding="utf-8", timeout=10,
        )
    assert failed_write.returncode == 1 and "failed to write reply" in failed_write.stderr

    written, called, *rejected, pulse = run.exchange([
        {"cmd": "set_external", "name": "x", "value": 3},
        {"cmd": "call_main_only"},
        {"cmd": "call", "name": "px_only"},
        {"cmd": "call_group", "name": "all", "extra": 1},
        {"cmd": "call_cleanup", "extra": 1},
        {"cmd": "get_output", "name": "x", "extra": 1},
        {"cmd": "set_external", "name": "x", "value": 4, "extra": 1},
        {"cmd": "get_event", "name": "x_pulse"},
    ])
    assert written == called == {"status": "ok"}
    assert all(reply["status"] == "error" for reply in rejected)
    assert pulse == {"status": "ok", "data": 3, "fired": True}

    values = (1.25, "inf", "-inf", None)
    for name in ("x", "y"):
        commands = []
        for value in values:
            commands.append({"cmd": "set_external", "name": name, "value": value})
            commands.append({"cmd": "get_output", "name": name})
        replies = run.exchange(commands)
        assert replies[::2] == [{"status": "ok"}] * len(values)
        assert replies[1::2] == [{"status": "ok", "data": value} for value in values]

    first, *errors, x, y = run.exchange([
        {"cmd": "set_external", "name": "x", "value": 7},
        "{",
        {"cmd": "unknown"},
        {"cmd": "set_external", "name": "x", "value": True},
        {"cmd": "set_external", "name": "x", "value": "Infinity"},
        {"cmd": "set_external", "name": "y", "value": "-Infinity"},
        {"cmd": "set_external", "name": "y", "value": "NaN"},
        {"cmd": "set_external", "name": "x", "value": -1e40},
        '{"cmd":"set_external","name":"y","value":1e400}',
        '{"cmd":"set_external","name":"y","value":1,"value":2}',
        '{"cmd":"set_external","name":"y","value":3}\0garbage',
        {"cmd": "get_output", "name": "x"},
        {"cmd": "get_output", "name": "y"},
    ])
    assert first == {"status": "ok"}
    for reply in errors:
        assert reply["status"] == "error" and reply["message"]
    assert x == {"status": "ok", "data": 7}
    assert y == {"status": "ok", "data": None}


def test_live_board_keeps_state_between_commands(builtin_server: tuple[Server, Path]) -> None:
    server, _ = builtin_server
    with server.start() as board, server.start() as other:
        board.set(x=3, buf=[1, 2, 3])
        board.call(cleanup=False)
        assert board.event("x_pulse") == (3, True)
        with pytest.raises(BoardError, match="number"):
            board.set(x="bad")
        assert board.event("x_pulse") == (3, True)
        board.cleanup()
        assert board.event("x_pulse") == (3, False)
        assert board.get("x") == 3 and other.get("x") is None

        board.set(y=5)
        board.call("all", cleanup=False)
        assert board.event("y_pulse") == (5, True)
        board.call("all")
        assert board.event("y_pulse") == (5, False)


@pytest.mark.parametrize("use", [lambda board: None, lambda board: board.call()])
def test_live_board_reports_why_it_exited(
    builtin_server: tuple[Server, Path], use: Callable[[Board], None]
) -> None:
    server, _ = builtin_server
    with pytest.raises(subprocess.CalledProcessError) as failure, server.start("{}") as board:
        use(board)
    assert failure.value.returncode == 1
    assert "expected parameter array" in failure.value.stderr


@pytest.mark.parametrize(("script", "error", "shown"), [
    (r"sys.stderr.buffer.write(b'bad \xff'); sys.exit(3)",
     subprocess.CalledProcessError, ("status 3", "bad \ufffd")),
    ("print('debug', flush=True); sys.stderr.write('boom'); sys.exit(7)",
     json.JSONDecodeError, ("'debug\\n'", "status 7", "boom")),
    ("sys.stderr.write('stuck'); sys.stderr.flush(); time.sleep(60)",
     subprocess.TimeoutExpired, ("stuck",)),
])
def test_failure_shows_exit_status_and_stderr(
    monkeypatch: pytest.MonkeyPatch, script: str, error: type[Exception], shown: tuple[str, ...]
) -> None:
    monkeypatch.setattr("tests.emit.server._TIMEOUT", 1, raising=False)
    server = Server((sys.executable, "-c", f"import sys, time; {script}"))
    with pytest.raises(error) as failure, server.start() as board:
        board.call()
    notes = "\n".join(getattr(failure.value, "__notes__", ()))
    for text in shown:
        assert text in notes


@pytest.mark.parametrize(("code", "error"), [
    (0, AssertionError), (5, subprocess.CalledProcessError),
])
def test_output_during_shutdown_fails(code: int, error: type[Exception]) -> None:
    script = f"import sys; sys.stdin.read(); print('late'); sys.exit({code})"
    with pytest.raises(error), Server((sys.executable, "-c", script)).start():
        pass


def _assert_exact_integer_write(run: Server, name: str, good: str, bad: str) -> None:
    event = {"cmd": "get_event", "name": f"{name}_pulse"}
    stored, before, cleared, rejected, after = run.exchange([
        f'{{"cmd":"set_external","name":"{name}","value":{good}}}',
        event,
        {"cmd": "call"},
        f'{{"cmd":"set_external","name":"{name}","value":{bad}}}',
        event,
    ])
    assert stored == cleared == {"status": "ok"}
    assert before == {"status": "ok", "data": json.loads(good), "fired": True}
    assert rejected["status"] == "error" and rejected["message"]
    assert after == {"status": "ok", "data": before["data"], "fired": False}


@pytest.mark.parametrize("sign", ["", "-"])
@pytest.mark.parametrize(("name", "good", "bad"), [
    ("x", "16777218", "16777217"),
    ("y", "18446744073709551616", "9007199254740993"),
    ("y", "9007199254740994", "18446744073709551617"),
])
def test_exact_integer_requests(
    builtin_server: tuple[Server, Path], name: str, sign: str, good: str, bad: str
) -> None:
    run, _ = builtin_server
    _assert_exact_integer_write(run, name, sign + good, sign + bad)


@pytest.mark.parametrize("sign", ["", "-"])
def test_bad_integer_preserves_buffer(builtin_server: tuple[Server, Path], sign: str) -> None:
    run, _ = builtin_server
    _assert_exact_integer_write(
        run, "buf", "[1,2,3]", f"[4,{sign}18446744073709551617,6]"
    )


@pytest.fixture(scope="module")
def aggregate_server(tmp_path_factory: pytest.TempPathFactory) -> Server:
    root = tmp_path_factory.mktemp("aggregate_server")
    (root / "custom_structural.hpp").write_text(_CUSTOM_HEADER, encoding="utf-8")
    (root / "quote.hpp").write_text("""\
#pragma once
#include <nodes/structs.hpp>
#include <tapeout/node.hpp>
#include <array>
#include <cstdint>
#include <string>

struct Quote {
    const int id = 42;
    double price = -1;
};

template <>
struct tapeout::ValueSpec<Quote> {
    static constexpr Quote invalid() noexcept { return {}; }
    static constexpr void invalidate(Quote& q) noexcept { q.price = -1; }
    static constexpr bool is_valid(const Quote& q) noexcept { return q.price >= 0; }
};

struct ConstantQuote {
    static constexpr ConstantQuote init(tapeout::ConstOut<Quote, "out"> out) {
        (*out).price = 9.5;
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, ConstantQuote, init)>;
};

TAPEOUT_TYPE(Quote, "quote.hpp");
TAPEOUT_TYPE(ConstantQuote, "quote.hpp");

using Readings = std::array<tapeout_test::LabelledReading, 1>;

template <>
struct tapeout::ValueSpec<Readings> {
    static Readings invalid() noexcept { return {}; }
    static void invalidate(Readings& r) noexcept { r = {}; }
    static bool is_valid(const Readings& r) noexcept { return !r[0].label.empty(); }
};

struct Source {
    const char* name = nullptr;
};

template <>
struct tapeout::ValueSpec<Source> {
    static Source invalid() noexcept { return {}; }
    static void invalidate(Source& s) noexcept { s = {}; }
    static bool is_valid(const Source& s) noexcept { return s.name != nullptr; }
};

struct Count {
    int value = -1;
};

template <>
struct tapeout::ValueSpec<Count> {
    static Count invalid() noexcept { return {}; }
    static void invalidate(Count& c) noexcept { c = {}; }
    static bool is_valid(const Count& c) noexcept { return c.value >= 0; }
};

struct Record {
    std::string label;
    std::int8_t offset;
    std::uint8_t rank;
    std::int64_t low;
    std::uint64_t high;
    bool enabled;
    Count count;
    std::array<Count, 2> history;
};

template <>
struct tapeout::ValueSpec<Record> {
    static Record invalid() noexcept { return {}; }
    static void invalidate(Record& r) noexcept { r.label.clear(); }
    static bool is_valid(const Record& r) noexcept { return !r.label.empty(); }
};

struct Samples {
    static Samples init(tapeout::Out<Readings, "readings"> readings,
                        tapeout::Out<Source, "source"> source,
                        tapeout::Out<Record, "record"> record) {
        readings.set(Readings{{{"inf", -2.5}}});
        source.set({"sensor"});
        record.set({"initial", 0, 0, 0, 0, false, {}, {Count{3}, Count{}}});
        return {};
    }
    using tapeout_methods = tapeout::methods<TAPEOUT_METHOD(init, Samples, init)>;
};

TAPEOUT_TYPE(Readings, "quote.hpp");
TAPEOUT_TYPE(Source, "quote.hpp");
TAPEOUT_TYPE(Count, "quote.hpp");
TAPEOUT_TYPE(Record, "quote.hpp");
TAPEOUT_TYPE(Samples, "quote.hpp");
""", encoding="utf-8")
    registry = load_registry_schema(dump_registry(root, """\
#include "custom_structural.hpp"
#include "quote.hpp"
#include <tapeout/registry.hpp>
#include <iostream>

static const tapeout::Register<ConstantQuote> quote{};
static const tapeout::Register<Samples> samples{};
static const tapeout::RegisterFamily<struct_test::FillVec> fill{};

int main() { return tapeout::dump_registry(std::cout, std::cerr); }
"""))
    main = root / "main.cpp"
    main.write_text("""\
#include "custom_structural.hpp"
#include "quote.hpp"
#include <tapeout/testing/server.hpp>

int main(int argc, char** argv) {
    using struct_test::Vec;
    return tapeout::testing::server<Quote, Vec<3>, Vec<5>, Readings, Source, Record>(argc, argv);
}
""", encoding="utf-8")
    empty = plan(ExecutionGraph())
    vec = registry.type_map()["Vec"]
    externals: dict[str, str | ValueType] = {
        "quote": "Quote",
        "v3": build_value_type(vec, {"n": 3}),
        "v5": build_value_type(vec, {"n": 5}),
        "readings": "Readings", "source": "Source", "record": "Record",
    }
    spec = BoardSpec(
        instances={0: Instance("ConstantQuote", {}), 1: Instance("Samples", {})},
        externals=externals, buffers={}, calls={}, events={},
        outputs={
            "constant": Ref(OutputRef(0, "out")),
            "borrowed": Ref(OutputRef(1, "readings")),
            "origin": Ref(OutputRef(1, "source")),
            "initial": Ref(OutputRef(1, "record")),
            "v3_pulse": Ref(ExternalRef("v3")),
            **{name: Ref(ExternalRef(name)) for name in externals},
        },
        output_events={"v3_pulse": ExternalRef("v3")},
        entries={"all": Entry(empty, tuple(externals))}, propagation=empty,
    )
    return build_server(root, emit_board(registry, spec, shared=True), main=main)


def test_nonassignable_output(aggregate_server: Server) -> None:
    constant, rejected, unchanged = aggregate_server.exchange([
        {"cmd": "get_output", "name": "constant"},
        {"cmd": "set_external", "name": "quote", "value": {"id": 42, "price": 3}},
        {"cmd": "get_output", "name": "quote"},
    ])
    assert constant == {"status": "ok", "data": {"id": 42, "price": 9.5}}
    assert (
        rejected["status"] == "error"
        and isinstance(rejected["message"], str)
        and "quote" in rejected["message"]
    )
    assert unchanged == {"status": "ok", "data": None}


def test_concrete_vector_types(aggregate_server: Server) -> None:
    three = {"data": [1.5, "inf", "-inf"]}
    five = {"data": [2, None, 4, 5, 6]}
    first, second, v3, v5, short, long, invalid, unchanged = aggregate_server.exchange([
        {"cmd": "set_external", "name": "v3", "value": three},
        {"cmd": "set_external", "name": "v5", "value": five},
        {"cmd": "get_output", "name": "v3"},
        {"cmd": "get_output", "name": "v5"},
        {"cmd": "set_external", "name": "v5", "value": three},
        {"cmd": "set_external", "name": "v5", "value": {"data": [9, 8, 7, 6, 5, 4]}},
        {"cmd": "set_external", "name": "v5", "value": {"data": [9, 8, 7, 6, True]}},
        {"cmd": "get_output", "name": "v5"},
    ])
    assert first == second == {"status": "ok"}
    assert v3 == {"status": "ok", "data": three}
    assert v5 == unchanged == {"status": "ok", "data": five}
    for reply in (short, long, invalid):
        assert reply["status"] == "error" and reply["message"]


@pytest.mark.parametrize("sign", ["", "-"])
def test_bad_integer_preserves_nested_value(aggregate_server: Server, sign: str) -> None:
    _assert_exact_integer_write(
        aggregate_server, "v3", '{"data":[1,2,3]}', f'{{"data":[4,{sign}9007199254740993,6]}}'
    )


def test_borrowed_fields_are_read_only(aggregate_server: Server) -> None:
    readings = [{"label": "inf", "reading": -2.5}]
    source = {"name": "sensor"}
    for name, output, data in (("readings", "borrowed", readings), ("source", "origin", source)):
        rejected, unchanged, borrowed = aggregate_server.exchange([
            {"cmd": "set_external", "name": name, "value": data},
            {"cmd": "get_output", "name": name},
            {"cmd": "get_output", "name": output},
        ])
        assert rejected["status"] == "error" and rejected["message"]
        assert unchanged == {"status": "ok", "data": None}
        assert borrowed == {"status": "ok", "data": data}


def test_owned_strings_and_nested_invalid_values(aggregate_server: Server) -> None:
    record = {
        "label": "a label longer than the small string buffer",
        "offset": -128, "rank": 255, "low": -(2**63), "high": 2**64 - 1,
        "enabled": True, "count": None, "history": [None, {"value": 5}],
    }
    stored, initial, later, read = aggregate_server.exchange([
        {"cmd": "set_external", "name": "record", "value": record},
        {"cmd": "get_output", "name": "initial"},
        {"cmd": "set_external", "name": "v3", "value": {"data": [2, 3, 4]}},
        {"cmd": "get_output", "name": "record"},
    ])
    assert stored == later == {"status": "ok"}
    assert initial == {"status": "ok", "data": {
        "label": "initial", "offset": 0, "rank": 0, "low": 0, "high": 0,
        "enabled": False, "count": None, "history": [{"value": 3}, None],
    }}
    assert read == {"status": "ok", "data": record}
    assert isinstance(read["data"], dict) and read["data"]["enabled"] is True


@pytest.mark.parametrize(("field", "bad"), [
    ("offset", -129), ("offset", 128), ("rank", -1), ("rank", 256),
    ("low", -(2**63) - 1), ("low", 2**63), ("high", -1), ("high", 2**64),
    ("low", True), ("rank", False), ("offset", 1.9), ("high", 1.0),
    ("enabled", 1), ("enabled", "false"), ("label", 123), ("label", None),
    ("history", [{"value": 8}, {"value": False}]),
])
def test_rejected_scalar_preserves_record(
    aggregate_server: Server, field: str, bad: object
) -> None:
    record = {
        "label": "original", "offset": 127, "rank": 0, "low": 2**63 - 1, "high": 0,
        "enabled": False, "count": {"value": 7}, "history": [None, None],
    }
    stored, rejected, read = aggregate_server.exchange([
        {"cmd": "set_external", "name": "record", "value": record},
        {"cmd": "set_external", "name": "record",
         "value": {**record, "label": "changed", field: bad}},
        {"cmd": "get_output", "name": "record"},
    ])
    assert stored == {"status": "ok"}
    assert rejected["status"] == "error" and rejected["message"]
    assert read == {"status": "ok", "data": record}
    assert isinstance(read["data"], dict) and read["data"]["enabled"] is False
