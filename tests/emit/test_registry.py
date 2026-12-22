"""Native boards require public C++ names and headers only for the entries they use."""

import json
from pathlib import Path
from typing import Any

import pytest

from tapeout.emit import (
    BoardSpec,
    Buffer,
    BufferRef,
    Copy,
    Entry,
    Instance,
    Method,
    Ref,
    emit_board,
)
from tapeout.ir.refs import ExternalRef
from tapeout.registry import load_registry_schema
from tapeout.sort.types import ExecutionPlan, NodeId, NodeItem, PlainNode
from tests.emit import (
    REGISTRY_PATH,
    _compile_init_expect_failure,
    _compile_init_expect_success,
    compile_cpp,
)

_EMPTY = ExecutionPlan((), {}, {}, frozenset())
_READ = BoardSpec(
    instances={0: Instance("Read", {})}, externals={"price": "Price"}, buffers={}, calls={},
    events={}, outputs={}, entries={"all": Entry(_EMPTY, ("price",))}, propagation=_EMPTY,
)


@pytest.fixture
def registry() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "types": [{
            "name": "Price", "cpp_type": "double", "kind": "builtin",
            "cpp_header": "tapeout/value.hpp",
        }],
        "nodes": [{
            "name": "Read", "cpp_type": "Read", "cpp_header": "read.hpp",
            "params": {
                "type": "struct", "cpp_type": "Config", "cpp_header": "config.hpp",
                "fields": [{"name": "scale", "type": "f64", "cpp_type": "double"}],
            },
            "methods": [{"name": "init", "kind": "init", "ports": [
                {"name": "config", "kind": "param", "access": "read", "type": "struct"},
            ]}],
        }],
    }


@pytest.mark.parametrize("owner", ["Price", "Read", "Config"])
def test_missing_provider_identifies_owner(registry: dict[str, Any], owner: str) -> None:
    node = registry["nodes"][0]
    entry = {"Price": registry["types"][0], "Read": node, "Config": node["params"]}[owner]
    del entry["cpp_header"]
    schema = load_registry_schema(registry)
    with pytest.raises(ValueError, match=rf"{owner}.*cpp_header"):
        emit_board(schema, _READ)


@pytest.mark.parametrize(
    "spelling",
    [
        "::", "::::ns::T", "ns::", "ns::int", "void", "true", "const T", "::double",
        "unsigned float", "ns::Box<float>", "T*", "T&", "T; int x", "T /*x*/",
    ],
)
@pytest.mark.parametrize("owner", ["value", "node", "scalar param"])
def test_cpp_types_require_public_names_or_aliases(
    registry: dict[str, Any], owner: str, spelling: str
) -> None:
    node = registry["nodes"][0]
    if owner == "value":
        registry["types"][0]["cpp_type"] = spelling
    elif owner == "node":
        node["cpp_type"] = spelling
    else:
        node["params"] = {"cpp_type": spelling, "type": "f64"}
        node["methods"][0]["ports"][0]["type"] = "f64"
    schema = load_registry_schema(registry)
    with pytest.raises(ValueError, match="invalid cpp_type"):
        emit_board(schema, _READ)


@pytest.mark.parametrize("owner", ["node", "struct param"])
def test_arithmetic_spelling_cannot_name_a_class(registry: dict[str, Any], owner: str) -> None:
    node = registry["nodes"][0]
    entry = node if owner == "node" else node["params"]
    entry["cpp_type"] = "int"
    with pytest.raises(ValueError, match="invalid cpp_type 'int'"):
        emit_board(load_registry_schema(registry), _READ)


@pytest.mark.parametrize("name", ["namespace", "requires", "crédit", 'x"'])
def test_param_fields_must_be_cpp_identifiers(registry: dict[str, Any], name: str) -> None:
    registry["nodes"][0]["params"]["fields"][0]["name"] = name
    with pytest.raises(ValueError, match=r"Config.*invalid C\+\+ field"):
        emit_board(load_registry_schema(registry), _READ)


def test_port_name_cannot_escape_its_literal(registry: dict[str, Any]) -> None:
    registry["nodes"][0]["methods"][0]["ports"][0]["name"] = 'x"'
    with pytest.raises(ValueError, match="Read.*invalid port name"):
        emit_board(load_registry_schema(registry), _READ)


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("namespace", r"Quote.*invalid C\+\+ field"),
        ("requires", r"Quote.*invalid C\+\+ field"),
        ("crédit", r"Quote.*invalid C\+\+ field"),
        ("bid", "Price.*cpp_header"),
    ],
)
def test_exported_field_needs_an_identifier_and_value_provider(
    registry: dict[str, Any], field: str, error: str
) -> None:
    registry["types"].append({
        "name": "Quote", "cpp_type": "Quote", "kind": "struct", "cpp_header": "quote.hpp",
        "fields": [{"name": field, "type": "Price"}],
    })
    spec = BoardSpec(
        instances={}, externals={"q": "Quote"}, buffers={}, calls={}, events={},
        outputs={"bid": Ref(ExternalRef("q"), fields=(field,))},
        entries={"all": Entry(_EMPTY, ("q",))}, propagation=_EMPTY,
    )
    if field == "bid":
        del registry["types"][0]["cpp_header"]
    with pytest.raises(ValueError, match=error):
        emit_board(load_registry_schema(registry), spec)


@pytest.mark.parametrize("copy", [False, True], ids=["export", "copy"])
def test_projected_field_requires_exact_cpp_type(
    tmp_path: Path, registry: dict[str, Any], copy: bool
) -> None:
    registry["types"].extend([
        {
            "name": "Level", "cpp_type": "Level", "kind": "struct",
            "fields": [{"name": "price", "type": "Price"}, {"name": "size", "type": "Price"}],
        },
        {
            "name": "Book", "cpp_type": "Book", "kind": "struct", "cpp_header": "book.hpp",
            "fields": [{"name": "bid", "type": "Level"}],
        },
    ])
    price = Ref(ExternalRef("books"), 1, ("bid", "price"))
    prices = BufferRef(0)
    call = NodeId(0)
    plan = (
        ExecutionPlan((NodeItem(call),), {call: PlainNode()}, {}, frozenset()) if copy else _EMPTY
    )
    spec = BoardSpec(
        instances={}, externals={"books": Buffer("Book", 2)}, events={},
        buffers={prices: Buffer("Price", 1)} if copy else {},
        calls={call: Copy(price, Ref(prices, 0))} if copy else {},
        outputs={"price": Ref(prices, 0) if copy else price},
        entries={"all": Entry(plan, ("books",))}, propagation=plan,
    )
    bundle = emit_board(load_registry_schema(registry), spec, shared=False)
    header = """\
#pragma once
#include <tapeout/value.hpp>
struct Level { double price; double size; };
struct Book { Level bid; };
template<> struct tapeout::ValueSpec<Book> {
    static Book invalid() noexcept { return {}; }
    static void invalidate(Book& b) noexcept { b = {}; }
    static bool is_valid(const Book& b) noexcept { return b.bid.price > 0; }
};
"""
    path = tmp_path / "book.hpp"
    path.write_text(header)
    compile_cpp(tmp_path, """\
#include <book.hpp>
#include <host.hpp>
int main() {
    Host host(lookup("board"));
    auto books = host.input("books");
    static_cast<Book*>(books.data)[1].bid.price = 17.25;
    books.mark();
    host.run();
    assert(value(host.output("price")) == 17.25);
}
""", board=bundle)

    path.write_text(header.replace("double size", "float size"))
    _compile_init_expect_success(tmp_path, bundle)
    path.write_text(header.replace("double price", "float price"))
    stderr = _compile_init_expect_failure(tmp_path, bundle)
    assert "projected field Book.bid.price type does not match registry" in stderr


def test_projected_node_input_rejects_a_derived_field_type(tmp_path: Path) -> None:
    registry = json.loads(REGISTRY_PATH.read_text())
    registry["types"].append({
        "name": "Feed", "cpp_type": "Feed", "kind": "struct", "cpp_header": "feed.hpp",
        "fields": [{"name": "book", "type": "BBO"}],
    })
    call = NodeId(0)
    plan = ExecutionPlan((NodeItem(call),), {call: PlainNode()}, {}, frozenset())
    book = Ref(ExternalRef("feed"), fields=("book",))
    spec = BoardSpec(
        instances={0: Instance("MidPrice", {"bbo": book})}, externals={"feed": "Feed"},
        buffers={}, calls={call: Method(0, "compute")}, events={}, outputs={},
        entries={"all": Entry(plan, ("feed",))}, propagation=plan,
    )
    bundle = emit_board(load_registry_schema(registry), spec)
    header = """\
#pragma once
#include <nodes/structs.hpp>
using tapeout_test::BBO;
struct ExtendedBBO : BBO {};
struct Feed { BBO book; };
template<> struct tapeout::ValueSpec<Feed> {
    static Feed invalid() noexcept { return {}; }
    static void invalidate(Feed& f) noexcept { f = {}; }
    static bool is_valid(const Feed& f) noexcept { return f.book.bid.price > 0; }
};
"""
    path = tmp_path / "feed.hpp"
    path.write_text(header)
    _compile_init_expect_success(tmp_path, bundle)
    path.write_text(header.replace("BBO book", "ExtendedBBO book"))
    stderr = _compile_init_expect_failure(tmp_path, bundle)
    assert "projected field Feed.book type does not match registry" in stderr


def test_external_values_use_public_spellings_and_only_their_providers(tmp_path: Path) -> None:
    spellings = {
        "Count": "unsigned int", "Delta": "signed char", "Total": "long long",
        "Price": "long double", "Index": "Index", "Row": "ns::Row", "Col": "::ns::Col",
    }
    declarations = "\n".join(
        f"template<> struct tapeout::ValueSpec<{t}> : Number<{t}> {{}};"
        for t in spellings.values()
    )
    (tmp_path / "numbers-v2.hpp").write_text("""\
#pragma once
#include <tapeout/value.hpp>
using Index = long;
namespace ns { using Row = short; using Col = unsigned short; }
template<class T> struct Number {
    static T invalid() noexcept { return 42; }
    static void invalidate(T& n) noexcept { n = invalid(); }
    static bool is_valid(T n) noexcept { return n != invalid(); }
};
""" + declarations)
    schema = load_registry_schema({
        "schema_version": 2,
        "types": [
            *({"name": name, "cpp_type": t, "kind": "opaque", "cpp_header": "numbers-v2.hpp"}
              for name, t in spellings.items()),
            {"name": "Unused", "cpp_type": "Box<float>", "kind": "opaque"},
        ],
        "nodes": [{"name": "Other", "cpp_type": "Other<int>",
                   "methods": [{"name": "run", "kind": "compute"}]}],
    })
    spec = BoardSpec(
        instances={}, externals={name: name for name in spellings}, buffers={}, calls={}, events={},
        outputs={}, entries={"all": Entry(_EMPTY, tuple(spellings))}, propagation=_EMPTY,
    )
    compile_cpp(tmp_path, """\
#include <host.hpp>
int main() {
    Host host(lookup("board"));
    assert(*static_cast<unsigned int*>(host.input("Count").data) == 42);
    assert(*static_cast<unsigned short*>(host.input("Col").data) == 42);
}
""", board=emit_board(schema, spec, shared=False))
