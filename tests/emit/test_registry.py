"""Native boards require public C++ names and headers only for the entries they use."""

from pathlib import Path
from typing import Any

import pytest

from tapeout.emit import BoardSpec, Entry, Instance, Ref, emit_board
from tapeout.ir.refs import ExternalRef
from tapeout.registry import load_registry_schema
from tapeout.sort.types import ExecutionPlan
from tests.emit import compile_cpp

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
