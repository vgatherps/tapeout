"""C++20 spellings for registry entries used by a native board."""

import re

from tapeout.registry import NodeSpec, TypeSpec

# Match the public spellings accepted by <tapeout/name.hpp>.
_BUILTIN_CPP_TYPES = frozenset({
    "bool", "char", "signed char", "unsigned char", "wchar_t", "char8_t", "char16_t",
    "char32_t", "float", "double", "long double", "int", "signed", "signed int",
    "unsigned", "unsigned int", "short", "short int", "signed short", "signed short int",
    "unsigned short", "unsigned short int", "long", "long int", "signed long",
    "signed long int", "unsigned long", "unsigned long int", "long long", "long long int",
    "signed long long", "signed long long int", "unsigned long long", "unsigned long long int",
})

_CPP_KEYWORDS = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
    "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class", "compl", "concept",
    "const", "consteval", "constexpr", "constinit", "const_cast", "continue", "co_await",
    "co_return", "co_yield", "decltype", "default", "delete", "do", "double", "dynamic_cast",
    "else", "enum", "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
    "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static",
    "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local",
    "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})


def is_builtin_cpp_type(name: str) -> bool:
    return name in _BUILTIN_CPP_TYPES


def is_arithmetic_cpp_type(name: str) -> bool:
    """Built-in types and the standard integer aliases. Other aliases can name anything."""
    return is_builtin_cpp_type(name) or re.fullmatch(
        r"(::)?(std::)?(u?int(8|16|32|64)_t|size_t|ptrdiff_t)", name
    ) is not None


def cpp_type(name: str) -> str:
    """Registry names are global. Board and Params can shadow a node's own types."""
    return name if name.startswith("::") or is_builtin_cpp_type(name) else f"::{name}"


def _identifier(name: str) -> bool:
    return name.isascii() and name.isidentifier() and name not in _CPP_KEYWORDS


def _check_type(name: str, context: str, *, allow_builtin: bool = False) -> None:
    if allow_builtin and is_builtin_cpp_type(name):
        return
    if not all(_identifier(part) for part in name.removeprefix("::").split("::")):
        raise ValueError(f"{context}: invalid cpp_type {name!r}; use a public C++ name or alias")


def field_name(name: str, context: str) -> str:
    if not _identifier(name):
        raise ValueError(f"{context}: invalid C++ field name {name!r}")
    return name


def require_header(header: str | None, context: str) -> str:
    if header is None:
        raise ValueError(f"{context} is missing required cpp_header for C++ emission")
    return header


def node_header(node: NodeSpec) -> str:
    context = f"node {node.name!r}"
    _check_type(node.cpp_type, context)
    if node.params is not None:
        for struct in node.params.param_structs():
            assert struct.cpp_type is not None
            _check_type(struct.cpp_type, f"{context} params")
            for field in struct.fields:
                field_name(field.name, f"param struct {struct.cpp_type!r}")
    for np_spec in node.nttp_params:
        _check_type(
            np_spec.cpp_type,
            f"{context} NTTP param {np_spec.name!r}",
            allow_builtin=not np_spec.is_struct,
        )
    for method in node.methods:
        for port in method.ports:
            # Port names are string literals, not C++ tokens. Keywords are legal.
            if not port.name.isascii() or not port.name.isidentifier():
                raise ValueError(f"{context}: invalid port name {port.name!r}")
    return require_header(node.cpp_header, context)


def value_header(value: TypeSpec) -> str:
    context = f"type {value.name!r}"
    _check_type(value.cpp_type, context, allow_builtin=value.kind != "struct")
    return require_header(value.cpp_header, context)
